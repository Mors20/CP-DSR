"""Stage-3 GRPO for the CP-DSR Qwen3-TTS backbone on TORGO."""

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings, resolve_arguments as _cpdsr_argument_resolver
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)


import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import jiwer
import librosa
import numpy as np
import torch
import torch.distributed as dist
import torchaudio.functional as audio_functional
import whisper
from torch.optim import AdamW
from transformers import AutoProcessor

from ctc_frontend import AudioEncoder, FrozenCTCFrontend
from qwen_conditioned import (
    CTCConditionedQwen,
    inject_attention_lora,
    lora_state_dict,
    trainable_state_dict,
)
from train_stage2 import get_ctc_features, read_rows, role_ids, select_validation_rows


PUNCTUATION = re.compile(r"[^a-z0-9' ]+")
WHITESPACE = re.compile(r"\s+")


def normalize(text):
    text = str(text or "").lower().replace("-", " ")
    return WHITESPACE.sub(" ", PUNCTUATION.sub(" ", text)).strip()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--stage2-checkpoint", required=True)
    parser.add_argument("--ctc-checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--eval-manifest", required=True)
    parser.add_argument("--prompt-wav", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--whisper-root", required=True)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--utts-per-step", type=int, default=4)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--max-ref-words", type=int, default=4)
    parser.add_argument("--adv-eps", type=float, default=1e-4)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--smoke", action="store_true")
    return _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)


class WhisperReward:
    def __init__(self, name, download_root, device, speech_tokenizer):
        self.device = str(device)
        self.speech_tokenizer = speech_tokenizer
        self.model = whisper.load_model(name, download_root=download_root, device=device)

    @torch.inference_mode()
    def decode(self, codes):
        outputs = []
        for candidate in codes:
            wavs, sample_rate = self.speech_tokenizer.decode(
                [{"audio_codes": candidate}]
            )
            waveform = torch.as_tensor(wavs[0], dtype=torch.float32).flatten().cpu()
            if int(sample_rate) != 16000:
                waveform = audio_functional.resample(waveform, int(sample_rate), 16000)
            outputs.append(waveform.numpy())
        return outputs

    @torch.inference_mode()
    def score_group(self, codes, reference):
        reference = normalize(reference) or "<e>"
        results = []
        for waveform in self.decode(codes):
            hypothesis = normalize(
                self.model.transcribe(
                    waveform,
                    language="en",
                    fp16=self.device.startswith("cuda"),
                    verbose=False,
                )["text"]
            ) or "<e>"
            error = float(jiwer.wer(reference, hypothesis))
            reward = float(max(0.0, min(1.0, 1.0 - math.tanh(3.0 * error))))
            results.append((reward, error, hypothesis))
        return results


def sync_gradients(parameters, world_size, bucket_cap=25_000_000):
    if world_size <= 1:
        return
    bucket = []
    count = 0
    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        bucket.append(parameter.grad)
        count += parameter.grad.numel()
        if count >= bucket_cap:
            dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
            for gradient in bucket:
                gradient.div_(world_size)
            bucket = []
            count = 0
    if bucket:
        dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
        for gradient in bucket:
            gradient.div_(world_size)


def save_checkpoint(path, step, conditioned, optimizer, stage2_state, args, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_args = dict(stage2_state.get("args", {}))
    checkpoint_args["stage3_grpo"] = vars(args)
    # Keep Stage-2 Code-Predictor LoRA (frozen env) and overlay updated Talker LoRA.
    talker_state = dict(stage2_state["talker"])
    talker_state.update(trainable_state_dict(conditioned.talker))
    # Also persist any currently-frozen LoRA tensors for exact reload.
    talker_state.update(lora_state_dict(conditioned.talker))
    payload = {
        "step": int(step),
        "audio_encoder": stage2_state["audio_encoder"],
        "talker": talker_state,
        "gen_ctc_head": stage2_state["gen_ctc_head"],
        "optimizer": optimizer.state_dict(),
        "args": checkpoint_args,
        "stage2_parent": args.stage2_checkpoint,
        "metrics": metrics,
        "format": "cpdsr-qwen3tts-stage3-grpo-v2-cb0",
        "policy": "cb0_eos_sum_matched_sampling",
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def rollout_group(conditioned, source_condition, speaker_embedding, args):
    conditioned.talker.eval()
    try:
        with torch.inference_mode():
            candidates = [
                conditioned.generate_one(
                    None,
                    source_condition,
                    None,
                    speaker_embedding,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    # Disable HF repetition penalty so rollout matches CB0 replay filters.
                    repetition_penalty=1.0,
                )
                for _ in range(args.group_size)
            ]
        # Tensors created in inference mode cannot be saved for backward by the
        # teacher-forced policy pass. Clone them after leaving inference mode.
        return [candidate.clone() for candidate in candidates]
    finally:
        conditioned.talker.train()


@torch.inference_mode()
def lightweight_evaluate(
    conditioned,
    frontend,
    rows,
    speaker_embedding,
    reward,
    cache_dir,
    device,
    max_new_tokens,
):
    conditioned.eval()
    errors = []
    details = []
    try:
        for row in rows:
            raw = get_ctc_features(frontend, [row["src"]], cache_dir, device)[0]
            source_condition = conditioned.audio_encoder.encode_list([raw])[0]
            codes = conditioned.generate_one(
                None,
                source_condition,
                None,
                speaker_embedding,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
            _, error, hypothesis = reward.score_group(
                [codes], row.get("text_norm") or row.get("text")
            )[0]
            errors.append(error)
            details.append(
                {
                    "tag": row.get("tag"),
                    "group": row.get("group"),
                    "ref": row.get("text_norm") or row.get("text"),
                    "hyp": hypothesis,
                    "wer": error,
                }
            )
    finally:
        conditioned.talker.train()
        conditioned.audio_encoder.eval()
    return float(np.mean(errors)), details


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if distributed else "cuda")
    is_main = rank == 0
    seed = args.seed + rank * 1_000_003
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    output_dir = Path(args.output_dir)
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier(device_ids=[local_rank])

    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration

    stage2_state = _cpdsr_checkpoint_load(args.stage2_checkpoint, map_location="cpu", weights_only=False)
    stage2_args = stage2_state.get("args", {})
    if not bool(stage2_args.get("x_vector_only", False)):
        raise RuntimeError("The selected Stage-2 checkpoint is not x-vector-only")
    qwen = Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    adapters = inject_attention_lora(
        qwen.talker,
        rank=int(stage2_args.get("lora_r", 2)),
        alpha=int(stage2_args.get("lora_alpha", 8)),
        dropout=0.0,
    )
    qwen.talker.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    qwen.speech_tokenizer.model.to(device).eval()
    qwen.speech_tokenizer.device = device
    for parameter in qwen.speech_tokenizer.model.parameters():
        parameter.requires_grad = False
    qwen.speaker_encoder.eval()
    for parameter in qwen.speaker_encoder.parameters():
        parameter.requires_grad = False

    frontend = FrozenCTCFrontend(args.ctc_checkpoint, device)
    audio_encoder = AudioEncoder(
        input_dim=frontend.output_dim,
        output_dim=qwen.config.talker_config.hidden_size,
    ).to(device=device, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(args.model, fix_mistral_regex=True)
    conditioned = CTCConditionedQwen(qwen, audio_encoder, role_ids(processor, device)).to(device)
    conditioned.audio_encoder.load_state_dict(stage2_state["audio_encoder"])
    conditioned.talker.load_state_dict(stage2_state["talker"], strict=False)
    conditioned.audio_encoder.eval()
    for parameter in conditioned.audio_encoder.parameters():
        parameter.requires_grad = False
    # Freeze Code Predictor (including any injected LoRA): residual codebooks are
    # environment, analogous to VALL-E NAR. Only Talker LoRA remains trainable.
    frozen_predictor = 0
    for name, parameter in conditioned.talker.named_parameters():
        if "code_predictor" in name:
            parameter.requires_grad = False
            frozen_predictor += int(parameter.numel())
    conditioned.talker.train()
    for name, module in conditioned.talker.named_modules():
        if "code_predictor" in name:
            module.eval()

    prompt_audio, prompt_rate = librosa.load(args.prompt_wav, sr=24000, mono=True)
    with torch.inference_mode():
        speaker_embedding = qwen.extract_speaker_embedding(prompt_audio, prompt_rate).to(
            device=device, dtype=torch.bfloat16
        )
    reward = WhisperReward(
        args.whisper_model, args.whisper_root, device, qwen.speech_tokenizer
    )

    rows = []
    for row in read_rows(args.train_manifest):
        text = row.get("text_norm") or row.get("text") or ""
        if args.max_ref_words and len(text.split()) > args.max_ref_words:
            continue
        rows.append(row)
    if not rows:
        raise RuntimeError("No TORGO rows remain after filtering")
    eval_rows = select_validation_rows(read_rows(args.eval_manifest), args.eval_samples)
    policy_parameters = [p for p in conditioned.talker.parameters() if p.requires_grad]
    if not policy_parameters:
        raise RuntimeError("No trainable Talker LoRA parameters left after freezing Code Predictor")
    optimizer = AdamW(policy_parameters, lr=args.learning_rate)
    start_step = 0
    resume_path = args.resume or str(output_dir / "last.pt")
    if os.path.isfile(resume_path):
        resume_state = _cpdsr_checkpoint_load(resume_path, map_location="cpu", weights_only=False)
        resume_format = resume_state.get("format")
        if resume_format != "cpdsr-qwen3tts-stage3-grpo-v2-cb0":
            raise RuntimeError(
                f"Refusing to resume incompatible Stage3 format={resume_format!r}; "
                "use a fresh output directory for CB0-only v2"
            )
        conditioned.talker.load_state_dict(resume_state["talker"], strict=False)
        optimizer.load_state_dict(resume_state["optimizer"])
        start_step = int(resume_state["step"])
        print(json.dumps({"event": "resume", "step": start_step, "path": resume_path}), flush=True)

    if args.smoke:
        args.steps = start_step + 1
        args.utts_per_step = 1
        args.group_size = 2
        args.max_new_tokens = min(args.max_new_tokens, 80)
        args.save_every = 1
        args.eval_every = 0
        rows = rows[:8]
    if is_main and start_step == 0 and not args.smoke:
        # Identity checkpoint: greedy eval of step_0 must match Stage2 ALL WER.
        save_checkpoint(
            output_dir / "step_0.pt",
            0,
            conditioned,
            optimizer,
            stage2_state,
            args,
            {"step": 0, "note": "stage2_identity"},
        )
        save_checkpoint(
            output_dir / "last.pt",
            0,
            conditioned,
            optimizer,
            stage2_state,
            args,
            {"step": 0, "note": "stage2_identity"},
        )
        print(json.dumps({"event": "save", "step": 0, "note": "stage2_identity"}), flush=True)
    startup = {
        "event": "startup",
        "rank": rank,
        "world_size": world_size,
        "train_rows": len(rows),
        "eval_rows": len(eval_rows),
        "group_size": args.group_size,
        "max_ref_words": args.max_ref_words,
        "whisper_reward": args.whisper_model,
        "trainable_parameters": sum(p.numel() for p in policy_parameters),
        "frozen_code_predictor_parameters": frozen_predictor,
        "lora_modules": len(adapters),
        "policy": "cb0_eos_sum_matched_sampling",
        "format": "cpdsr-qwen3tts-stage3-grpo-v2-cb0",
        "start_step": start_step,
    }
    print(json.dumps(startup), flush=True)

    rolling = {"reward": 0.0, "best": 0.0, "wer": 0.0, "groups": 0, "updates": 0}
    started = time.time()
    step = start_step
    while not args.steps or step < args.steps:
        rng = random.Random(args.seed + rank * 1_000_003 + step * 9_176)
        batch = [rows[rng.randrange(len(rows))] for _ in range(args.utts_per_step)]
        optimizer.zero_grad(set_to_none=True)
        local_updates = 0
        samples_for_log = []
        for row in batch:
            with torch.no_grad():
                raw = get_ctc_features(frontend, [row["src"]], args.cache_dir, device)[0]
                source_condition = conditioned.audio_encoder.encode_list([raw])[0]
            candidates = rollout_group(conditioned, source_condition, speaker_embedding, args)
            scored = reward.score_group(candidates, row.get("text_norm") or row.get("text"))
            rewards = np.asarray([item[0] for item in scored], dtype=np.float32)
            errors = np.asarray([item[1] for item in scored], dtype=np.float32)
            rolling["reward"] += float(rewards.mean())
            rolling["best"] += float(rewards.max())
            rolling["wer"] += float(errors.mean())
            rolling["groups"] += 1
            if len(samples_for_log) < 2:
                samples_for_log.append(
                    {
                        "ref": row.get("text_norm") or row.get("text"),
                        "rewards": rewards.tolist(),
                        "wers": errors.tolist(),
                        "hyps": [item[2] for item in scored],
                    }
                )
            if float(rewards.std()) < 1e-6:
                continue
            advantages = (rewards - rewards.mean()) / (rewards.std() + args.adv_eps)
            for candidate, advantage in zip(candidates, advantages):
                if not int(candidate.shape[0]):
                    continue
                log_probability = conditioned.sequence_log_probability(
                    None,
                    source_condition,
                    None,
                    candidate,
                    speaker_embedding,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                )
                loss = -(float(advantage) * log_probability) / (
                    args.utts_per_step * args.group_size
                )
                loss.backward()
                local_updates += 1
        global_updates = torch.tensor(local_updates, device=device, dtype=torch.long)
        if distributed:
            dist.all_reduce(global_updates, op=dist.ReduceOp.SUM)
        if int(global_updates.item()) > 0:
            sync_gradients(policy_parameters, world_size)
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(policy_parameters, 1.0))
            optimizer.step()
        else:
            gradient_norm = 0.0
        step += 1
        rolling["updates"] += int(global_updates.item())

        if step % args.log_every == 0 or args.smoke:
            groups = max(1, rolling["groups"])
            record = {
                "event": "train",
                "step": step,
                "reward": rolling["reward"] / groups,
                "best_of_group": rolling["best"] / groups,
                "sequence_wer": rolling["wer"] / groups,
                "updates": rolling["updates"],
                "gradient_norm": gradient_norm,
                "seconds": round(time.time() - started, 1),
                "samples": samples_for_log if is_main else [],
            }
            if is_main:
                print(json.dumps(record, ensure_ascii=False), flush=True)
            rolling = {"reward": 0.0, "best": 0.0, "wer": 0.0, "groups": 0, "updates": 0}
            started = time.time()

        metrics = {"step": step}
        if args.eval_every and step % args.eval_every == 0:
            if distributed:
                dist.barrier(device_ids=[local_rank])
            if is_main:
                eval_wer, details = lightweight_evaluate(
                    conditioned,
                    frontend,
                    eval_rows,
                    speaker_embedding,
                    reward,
                    args.cache_dir,
                    device,
                    args.max_new_tokens,
                )
                metrics["light_eval_wer"] = eval_wer
                report = output_dir / f"light_eval_step_{step}.json"
                report.write_text(
                    json.dumps({"step": step, "wer": eval_wer, "details": details}, indent=2),
                    encoding="utf-8",
                )
                print(json.dumps({"event": "light_eval", "step": step, "wer": eval_wer}), flush=True)
            if distributed:
                dist.barrier(device_ids=[local_rank])

        if args.save_every and step % args.save_every == 0:
            if is_main:
                save_checkpoint(
                    output_dir / "last.pt",
                    step,
                    conditioned,
                    optimizer,
                    stage2_state,
                    args,
                    metrics,
                )
                save_checkpoint(
                    output_dir / f"step_{step}.pt",
                    step,
                    conditioned,
                    optimizer,
                    stage2_state,
                    args,
                    metrics,
                )
                print(json.dumps({"event": "save", "step": step}), flush=True)
            if distributed:
                dist.barrier(device_ids=[local_rank])
    if is_main:
        (output_dir / "COMPLETE").touch()
        print(json.dumps({"event": "complete", "step": step}), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
