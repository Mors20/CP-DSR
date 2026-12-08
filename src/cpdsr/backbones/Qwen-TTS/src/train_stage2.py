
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
import hashlib
import json
import os
import random
import time
from pathlib import Path

import librosa
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor

from ctc_frontend import AudioEncoder, FrozenCTCFrontend
from qwen_conditioned import (
    CTCConditionedQwen,
    GenCTCHead,
    inject_attention_lora,
    trainable_state_dict,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--ctc-checkpoint", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--prompt-wav", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=0)
    parser.add_argument("--lora-alpha", type=int, default=8)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--x-vector-only", action="store_true")
    parser.add_argument("--audio-learning-rate", type=float, default=2e-4)
    parser.add_argument("--gen-ctc-learning-rate", type=float, default=1e-3)
    parser.add_argument("--gen-ctc-weight", type=float, default=0.3)
    parser.add_argument("--gen-ctc-ramp-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--milestone-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-samples", type=int, default=8)
    parser.add_argument("--max-source-seconds", type=float, default=18.0)
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument("--resume", default="")
    parser.add_argument("--smoke", action="store_true")
    return _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)


def read_rows(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = _cpdsr_json_loads(line)
            if not row.get("src") or not row.get("tgt"):
                raise ValueError(f"Manifest row lacks src/tgt: {row}")
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise RuntimeError(f"No usable rows in {path}")
    return rows


def select_validation_rows(rows, limit):
    if not limit or len(rows) <= limit:
        return rows
    groups = {}
    for row in rows:
        groups.setdefault(row.get("group", "unknown"), []).append(row)
    if len(groups) <= 1:
        return rows[:limit]
    selected = []
    offsets = {group: 0 for group in groups}
    ordered_groups = sorted(groups)
    while len(selected) < limit:
        made_progress = False
        for group in ordered_groups:
            offset = offsets[group]
            if offset < len(groups[group]):
                selected.append(groups[group][offset])
                offsets[group] += 1
                made_progress = True
                if len(selected) == limit:
                    break
        if not made_progress:
            break
    return selected


class PairDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def cache_path(cache_dir, namespace, audio_path):
    stat = os.stat(audio_path)
    key = hashlib.sha1(
        f"{audio_path}\0{stat.st_size}\0{stat.st_mtime_ns}".encode()
    ).hexdigest()
    path = Path(cache_dir) / namespace / key[:2] / f"{key}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_ctc_features(frontend, paths, cache_dir, device):
    results = [None] * len(paths)
    missing_paths = []
    missing_indices = []
    for index, path in enumerate(paths):
        target = cache_path(cache_dir, "ctc_frame_average", path)
        if target.exists():
            results[index] = _cpdsr_checkpoint_load(target, map_location=device, weights_only=True)
        else:
            missing_paths.append(path)
            missing_indices.append(index)
    if missing_paths:
        computed = frontend.encode_files(missing_paths, device)
        for index, path, features in zip(missing_indices, missing_paths, computed):
            cpu_features = features.detach().clone().to(torch.float16).cpu()
            target = cache_path(cache_dir, "ctc_frame_average", path)
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            torch.save(cpu_features, temporary)
            os.replace(temporary, target)
            results[index] = cpu_features.to(device)
    return [
        item.to(device=device, dtype=torch.bfloat16).clone() for item in results
    ]


def get_codec_codes(speech_tokenizer, paths, cache_dir, device):
    results = []
    for path in paths:
        target = cache_path(cache_dir, "qwen_12hz_codes", path)
        if target.exists():
            codes = _cpdsr_checkpoint_load(target, map_location="cpu", weights_only=True)
        else:
            with torch.inference_mode():
                output = speech_tokenizer.encode(path)
            codes = output.audio_codes[0].detach().clone().long().cpu()
            temporary = target.with_suffix(".tmp")
            torch.save(codes, temporary)
            os.replace(temporary, target)
        results.append(codes.to(device).clone())
    return results


def role_ids(processor, device):
    text = "<|im_start|>assistant\nx<|im_end|>\n<|im_start|>assistant\n"
    ids = processor(text=text, return_tensors="pt")["input_ids"][0]
    return ids[:3].to(device)


def save_checkpoint(path, step, model, gen_ctc_head, optimizer, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "step": step,
            "audio_encoder": model.audio_encoder.state_dict(),
            "talker": (
                trainable_state_dict(model.talker)
                if args.lora_r > 0
                else model.talker.state_dict()
            ),
            "gen_ctc_head": gen_ctc_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
            "format": "cpdsr-qwen3tts-stage2-v3-genctc-lora",
        },
        temporary,
    )
    os.replace(temporary, path)


@torch.inference_mode()
def lightweight_validate(
    conditioned,
    frontend,
    rows,
    prompt_condition_raw,
    prompt_codes,
    speaker_embedding,
    speech_tokenizer,
    gen_ctc_head,
    cache_dir,
    device,
):
    conditioned.talker.eval()
    conditioned.audio_encoder.eval()
    gen_ctc_head.eval()
    totals = {
        "loss": 0.0,
        "talker_loss": 0.0,
        "predictor_loss": 0.0,
        "gen_ctc_loss": 0.0,
        "cb0_acc": 0.0,
        "eos_acc": 0.0,
        "predictor_acc": 0.0,
    }
    predictor_by_codebook = None
    try:
        for row in rows:
            source_raw = get_ctc_features(frontend, [row["src"]], cache_dir, device)
            target_codes = get_codec_codes(
                speech_tokenizer, [row["tgt"]], cache_dir, device
            )
            source_condition = conditioned.audio_encoder.encode_list(source_raw)
            prompt_condition = (
                [None]
                if prompt_condition_raw is None
                else conditioned.audio_encoder.encode_list([prompt_condition_raw])
            )
            batch = conditioned.collate_sequences(
                prompt_condition,
                source_condition,
                [prompt_codes],
                target_codes,
                [speaker_embedding],
            )
            loss, metrics = conditioned.forward_batch(
                batch,
                gen_ctc_head=gen_ctc_head,
                texts=[row.get("text_norm") or row.get("text")],
                gen_ctc_weight=0.3,
            )
            totals["loss"] += float(loss)
            for key in totals.keys() - {"loss"}:
                totals[key] += float(metrics[key])
            values = metrics["predictor_acc_by_codebook"].float().cpu()
            predictor_by_codebook = (
                values if predictor_by_codebook is None else predictor_by_codebook + values
            )
    finally:
        conditioned.talker.train()
        conditioned.audio_encoder.train()
        gen_ctc_head.train()

    count = max(1, len(rows))
    result = {key: value / count for key, value in totals.items()}
    result["predictor_acc_by_codebook"] = (
        (predictor_by_codebook / count).tolist() if predictor_by_codebook is not None else []
    )
    return result


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    torch.manual_seed(0)
    random.seed(0)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    from qwen_tts.core.models.modeling_qwen3_tts import (
        Qwen3TTSForConditionalGeneration,
    )

    qwen = Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    qwen.speech_tokenizer.model.to(device)
    qwen.speech_tokenizer.device = device
    qwen.speech_tokenizer.model.eval()
    for parameter in qwen.speech_tokenizer.model.parameters():
        parameter.requires_grad = False
    qwen.speaker_encoder.eval()
    for parameter in qwen.speaker_encoder.parameters():
        parameter.requires_grad = False
    lora_adapters = []
    if args.lora_r > 0:
        lora_adapters = inject_attention_lora(
            qwen.talker,
            rank=args.lora_r,
            alpha=args.lora_alpha,
            dropout=args.lora_dropout,
        )
    qwen.talker.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    qwen.talker.train()

    frontend = FrozenCTCFrontend(args.ctc_checkpoint, device)
    audio_encoder = AudioEncoder(
        input_dim=frontend.output_dim,
        output_dim=qwen.config.talker_config.hidden_size,
    ).to(device=device, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(args.model, fix_mistral_regex=True)
    conditioned = CTCConditionedQwen(
        qwen, audio_encoder, role_ids(processor, device)
    ).to(device)
    gen_ctc_head = GenCTCHead(qwen.config.talker_config.hidden_size).to(
        device=device, dtype=torch.bfloat16
    )

    prompt_audio, prompt_rate = librosa.load(args.prompt_wav, sr=24000, mono=True)
    with torch.inference_mode():
        speaker_embedding = qwen.extract_speaker_embedding(
            prompt_audio, prompt_rate
        ).to(device=device, dtype=torch.bfloat16)
    if args.x_vector_only:
        prompt_condition_raw = None
        prompt_codes = None
    else:
        prompt_condition_raw = get_ctc_features(
            frontend, [args.prompt_wav], args.cache_dir, device
        )[0]
        prompt_codes = get_codec_codes(
            qwen.speech_tokenizer, [args.prompt_wav], args.cache_dir, device
        )[0]

    rows = read_rows(
        args.train_manifest, 24 if args.smoke else args.limit_rows
    )
    val_rows = select_validation_rows(read_rows(args.val_manifest), args.val_samples)
    random.shuffle(rows)
    loader = DataLoader(
        PairDataset(rows),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda values: values,
    )

    talker_parameters = [p for p in qwen.talker.parameters() if p.requires_grad]
    optimizer = AdamW(
        [
            {"params": talker_parameters, "lr": args.learning_rate},
            {"params": audio_encoder.parameters(), "lr": args.audio_learning_rate},
            {
                "params": gen_ctc_head.parameters(),
                "lr": args.gen_ctc_learning_rate,
            },
        ],
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    start_step = 0
    if args.resume:
        state = _cpdsr_checkpoint_load(args.resume, map_location="cpu", weights_only=False)
        conditioned.audio_encoder.load_state_dict(state["audio_encoder"])
        conditioned.talker.load_state_dict(
            state["talker"], strict=args.lora_r <= 0
        )
        if "gen_ctc_head" not in state:
            raise RuntimeError("Resume checkpoint lacks required GenCTC head")
        gen_ctc_head.load_state_dict(state["gen_ctc_head"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])

    trainable = sum(
        parameter.numel()
        for parameter in conditioned.parameters()
        if parameter.requires_grad
    ) + sum(parameter.numel() for parameter in gen_ctc_head.parameters())
    print(
        json.dumps(
            {
                "event": "startup",
                "train_rows": len(rows),
                "trainable_parameters": trainable,
                "adaptation": "lora" if args.lora_r > 0 else "full",
                "conditioning": (
                    "x_vector_only" if args.x_vector_only else "prompt_icl"
                ),
                "lora_rank": args.lora_r,
                "lora_modules": len(lora_adapters),
                "talker_hidden": qwen.config.talker_config.hidden_size,
                "codebooks": qwen.config.talker_config.num_code_groups,
                "prompt_frames": 0 if prompt_codes is None else int(prompt_codes.shape[0]),
                "start_step": start_step,
            }
        ),
        flush=True,
    )

    optimizer.zero_grad(set_to_none=True)
    iterator = iter(loader)
    step = start_step
    micro_step = 0
    rolling = 0.0
    rolling_count = 0
    started = time.time()
    maximum_steps = 4 if args.smoke else args.steps
    while not maximum_steps or step < maximum_steps:
        try:
            batch_rows = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch_rows = next(iterator)

        source_paths = [row["src"] for row in batch_rows]
        target_paths = [row["tgt"] for row in batch_rows]
        source_raw = get_ctc_features(
            frontend, source_paths, args.cache_dir, device
        )
        target_codes = get_codec_codes(
            qwen.speech_tokenizer, target_paths, args.cache_dir, device
        )
        source_condition = conditioned.audio_encoder.encode_list(source_raw)
        prompt_condition = (
            [None] * len(batch_rows)
            if prompt_condition_raw is None
            else conditioned.audio_encoder.encode_list(
                [prompt_condition_raw] * len(batch_rows)
            )
        )
        batch = conditioned.collate_sequences(
            prompt_condition,
            source_condition,
            [prompt_codes] * len(batch_rows),
            target_codes,
            [speaker_embedding] * len(batch_rows),
        )
        gen_ctc_ramp = min(
            1.0, (step + 1) / max(1, args.gen_ctc_ramp_steps)
        )
        loss, metrics = conditioned.forward_batch(
            batch,
            gen_ctc_head=gen_ctc_head,
            texts=[row.get("text_norm") or row.get("text") for row in batch_rows],
            gen_ctc_weight=args.gen_ctc_weight * gen_ctc_ramp,
        )
        (loss / args.grad_accum).backward()
        rolling += float(loss.detach())
        rolling_count += 1
        micro_step += 1
        if micro_step % args.grad_accum:
            continue

        next_step = step + 1
        warmup = min(1.0, next_step / max(1, args.warmup_steps))
        for group, base_lr in zip(
            optimizer.param_groups,
            [
                args.learning_rate,
                args.audio_learning_rate,
                args.gen_ctc_learning_rate,
            ],
        ):
            group["lr"] = base_lr * warmup
        torch.nn.utils.clip_grad_norm_(
            [p for p in conditioned.parameters() if p.requires_grad]
            + list(gen_ctc_head.parameters()),
            1.0,
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step = next_step

        if step == 1 or step % args.log_every == 0:
            print(
                json.dumps(
                    {
                        "event": "train",
                        "step": step,
                        "loss": rolling / max(1, rolling_count),
                        "talker_loss": float(metrics["talker_loss"]),
                        "predictor_loss": float(metrics["predictor_loss"]),
                        "gen_ctc_loss": float(metrics["gen_ctc_loss"]),
                        "gen_ctc_weight": args.gen_ctc_weight * gen_ctc_ramp,
                        "cb0_acc": float(metrics["cb0_acc"]),
                        "eos_acc": float(metrics["eos_acc"]),
                        "predictor_acc": float(metrics["predictor_acc"]),
                        "elapsed_seconds": round(time.time() - started, 1),
                        "source_units": [int(x.shape[0]) for x in source_raw],
                        "target_frames": [int(x.shape[0]) for x in target_codes],
                        "gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    }
                ),
                flush=True,
            )
            rolling = 0.0
            rolling_count = 0
        if args.val_every and step % args.val_every == 0:
            validation_started = time.time()
            validation = lightweight_validate(
                conditioned,
                frontend,
                val_rows,
                prompt_condition_raw,
                prompt_codes,
                speaker_embedding,
                qwen.speech_tokenizer,
                gen_ctc_head,
                args.cache_dir,
                device,
            )
            print(
                json.dumps(
                    {
                        "event": "val",
                        "step": step,
                        "samples": len(val_rows),
                        **validation,
                        "elapsed_seconds": round(time.time() - validation_started, 1),
                    }
                ),
                flush=True,
            )
        if step % args.save_every == 0 or step == maximum_steps:
            save_checkpoint(
                Path(args.output_dir) / "last.pt",
                step,
                conditioned,
                gen_ctc_head,
                optimizer,
                args,
            )
        if step % args.milestone_every == 0 or step == maximum_steps:
            save_checkpoint(
                Path(args.output_dir) / f"step_{step}.pt",
                step,
                conditioned,
                gen_ctc_head,
                optimizer,
                args,
            )


if __name__ == "__main__":
    main()
