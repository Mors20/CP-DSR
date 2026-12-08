#!/usr/bin/env python3
"""GRPO fine-tuning for the CP-DSR VALL-E AR policy on TORGO."""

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
import math
import os
import random
import re
import time
from dataclasses import dataclass

import jiwer
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from train_valle_ctc_stage2 import (
    PairDataset,
    SpeechTokenCache,
    build_condition,
    load_jsonl,
    speaker_id,
)
from valle_ctc_model import ValleCTCBackbone


@dataclass
class Rollout:
    tokens: list
    actions: list
    terminated: bool


def top_k_top_p_filter(logits, top_k=0, top_p=1.0):
    output = logits.clone()
    vocabulary = output.shape[-1]
    if top_k and top_k < vocabulary:
        threshold = output.topk(int(top_k), dim=-1).values[:, -1, None]
        output.masked_fill_(output < threshold, float("-inf"))
    if float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(output, descending=True, dim=-1)
        cumulative = sorted_logits.softmax(-1).cumsum(-1)
        remove = cumulative > float(top_p)
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        output.scatter_(1, sorted_indices, sorted_logits.masked_fill(remove, float("-inf")))
    return output


def allowed_logits(backbone, logits):
    """Map model IDs [0..1023, EOS=1326] to a contiguous GRPO action space."""
    return torch.cat(
        [
            logits[..., : backbone.ar.target_vocab_size],
            logits[..., backbone.ar.eos_target_id : backbone.ar.eos_target_id + 1],
        ],
        dim=-1,
    )


def sampling_log_probs(
    backbone,
    raw_logits,
    temperature,
    top_k,
    top_p,
    eos_allowed=True,
):
    """Exact behavior-policy distribution shared by rollout and replay."""
    logits = allowed_logits(backbone, raw_logits).float()
    if not eos_allowed:
        logits[..., int(backbone.ar.target_vocab_size)] = float("-inf")
    logits = logits / max(float(temperature), 1e-6)
    logits = top_k_top_p_filter(logits, top_k, top_p)
    return logits.log_softmax(-1)


@torch.no_grad()
def rollout_group(
    backbone,
    condition,
    condition_mask,
    group_size,
    temperature,
    top_k,
    top_p,
    min_tokens,
    max_tokens,
):
    phone, phone_mask = backbone._ar_phone_prefix(condition, condition_mask)
    phone = phone.expand(group_size, -1, -1).contiguous()
    phone_mask = phone_mask.expand(group_size, -1).contiguous()
    bos = torch.full(
        (group_size, 1), backbone.ar.bos_target_id, device=condition.device
    )
    inputs = torch.cat([phone, backbone.ar.model.model.embed_tokens(bos)], dim=1)
    attention = torch.cat([phone_mask, torch.ones_like(bos)], dim=1)
    token_lists = [[] for _ in range(group_size)]
    action_lists = [[] for _ in range(group_size)]
    terminated = [False] * group_size
    past = None
    eos_action = int(backbone.ar.target_vocab_size)

    for step in range(int(max_tokens)):
        current = inputs if past is None else inputs[:, -1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = backbone.ar.model.model(
                inputs_embeds=current,
                attention_mask=attention,
                past_key_values=past,
                use_cache=True,
                return_dict=True,
            )
            raw = backbone.ar.model.lm_head(output.last_hidden_state[:, -1]).float()
        past = output.past_key_values
        log_probs = sampling_log_probs(
            backbone,
            raw,
            temperature,
            top_k,
            top_p,
            eos_allowed=step >= int(min_tokens),
        )
        action = torch.multinomial(log_probs.exp(), 1).squeeze(-1)
        action = torch.where(
            torch.tensor(terminated, device=action.device),
            torch.full_like(action, eos_action),
            action,
        )
        model_token = action.clone()
        model_token[action == eos_action] = backbone.ar.eos_target_id

        for index, item in enumerate(action.tolist()):
            if terminated[index]:
                continue
            action_lists[index].append(int(item))
            if int(item) == eos_action:
                terminated[index] = True
            else:
                token_lists[index].append(int(item))
        if all(terminated):
            break
        inputs = backbone.ar.model.model.embed_tokens(model_token[:, None])
        attention = F.pad(attention, (0, 1), value=1)

    return [
        Rollout(tokens, actions, ended)
        for tokens, actions, ended in zip(token_lists, action_lists, terminated)
    ]


def sequence_log_prob(
    backbone,
    condition,
    condition_mask,
    actions,
    temperature,
    top_k,
    top_p,
    min_tokens,
):
    """Teacher-forced log pi(actions|condition), including terminal EOS when sampled."""
    if not actions:
        return torch.zeros((), device=condition.device)
    phone, phone_mask = backbone._ar_phone_prefix(condition, condition_mask)
    eos_action = int(backbone.ar.target_vocab_size)
    model_actions = torch.tensor(actions, device=condition.device, dtype=torch.long)
    model_actions = model_actions.clone()
    model_actions[model_actions == eos_action] = backbone.ar.eos_target_id
    bos = torch.full((1,), backbone.ar.bos_target_id, device=condition.device)
    teacher_ids = torch.cat([bos, model_actions[:-1]], dim=0)[None]
    inputs = torch.cat(
        [phone, backbone.ar.model.model.embed_tokens(teacher_ids)], dim=1
    )
    attention = torch.cat([phone_mask, torch.ones_like(teacher_ids)], dim=1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = backbone.ar.model.model(
            inputs_embeds=inputs,
            attention_mask=attention,
            use_cache=False,
            return_dict=True,
        )
        raw = backbone.ar.model.lm_head(
            output.last_hidden_state[:, phone.shape[1] :]
        ).float()
    replay_rows = []
    for position in range(len(actions)):
        replay_rows.append(
            sampling_log_probs(
                backbone,
                raw[:, position],
                temperature,
                top_k,
                top_p,
                eos_allowed=position >= int(min_tokens),
            )
        )
    log_probs = torch.stack(replay_rows, dim=1)
    action_tensor = torch.tensor(actions, device=condition.device, dtype=torch.long)
    positions = torch.arange(len(actions), device=condition.device)
    return log_probs[0, positions, action_tensor].sum()


def normalize_text(text):
    text = re.sub(r"[^A-Z0-9' ]+", " ", str(text or "").upper())
    return re.sub(r"\s+", " ", text).strip()


def standard_wer(reference, hypothesis):
    reference = normalize_text(reference)
    hypothesis = normalize_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return float(jiwer.wer(reference, hypothesis))


class WhisperWaveReward:
    def __init__(self, model_name, cache_root, device, codec, backbone):
        import whisper

        self.asr = whisper.load_model(model_name, download_root=cache_root, device=device)
        self.codec = codec
        self.backbone = backbone
        self.device = device

    @torch.no_grad()
    def decode_one(self, rollout, prompt_codes, index):
        if not rollout.tokens:
            return None
        rvq0 = torch.tensor(
            rollout.tokens, device=self.device, dtype=torch.long
        )[None]
        empty_condition = torch.zeros(
            (1, 0, self.backbone.ar_adapter[0].in_features),
            device=self.device,
        )
        empty_mask = torch.zeros((1, 0), device=self.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            codes = self.backbone.generate_nar(
                empty_condition, empty_mask, prompt_codes, rvq0
            )
        with torch.autocast("cuda", enabled=False):
            waveform = self.codec.decode(codes).detach().float().cpu().squeeze().numpy()
        return waveform

    @torch.no_grad()
    def score_group(self, rollouts, prompt_codes, reference):
        scored = []
        for index, rollout in enumerate(rollouts):
            waveform = self.decode_one(rollout, prompt_codes, index)
            if waveform is None:
                scored.append((0.0, 1.0, ""))
                continue
            hypothesis = self.asr.transcribe(
                waveform, language="en", fp16=True
            )["text"]
            error = standard_wer(reference, hypothesis)
            reward = float(max(0.0, min(1.0, 1.0 - math.tanh(3.0 * error))))
            scored.append((reward, error, hypothesis))
        return scored


def sync_gradients(parameters, world_size, bucket_limit=25_000_000):
    bucket = []
    count = 0
    for parameter in parameters:
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        bucket.append(parameter.grad)
        count += parameter.grad.numel()
        if count >= bucket_limit:
            dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
            for gradient in bucket:
                gradient.div_(world_size)
            bucket = []
            count = 0
    if bucket:
        dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
        for gradient in bucket:
            gradient.div_(world_size)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpdsr_root", required=True)
    parser.add_argument("--amphion_root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--fixed_reference_manifest", default="")
    parser.add_argument("--frontend_ckpt", required=True)
    parser.add_argument("--ar_ckpt", required=True)
    parser.add_argument("--nar_ckpt", required=True)
    parser.add_argument("--codec_dir", required=True)
    parser.add_argument("--stage2_ckpt", required=True)
    parser.add_argument("--token_cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--utts_per_step", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=25)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--min_tokens", type=int, default=5)
    parser.add_argument("--max_tokens", type=int, default=240)
    parser.add_argument("--max_ref_words", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--adv_eps", type=float, default=1e-4)
    parser.add_argument("--reward_asr", default="small")
    parser.add_argument("--whisper_cache", required=True)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--init_only", action="store_true")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    if args.fixed_reference_manifest:
        fixed_rows = load_jsonl(args.fixed_reference_manifest)
        if len(fixed_rows) != 1:
            raise ValueError("expected one fixed training-side acoustic reference")
        PairDataset.prompt = lambda self, index, seed=0, deterministic=False: fixed_rows[0]

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda")
    is_main = rank == 0
    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed + rank * 1000003)
    np.random.seed(args.seed + rank * 1000003)
    torch.manual_seed(args.seed + rank * 1000003)

    from cosy_core import Wav2VecFrontend
    from models.codec.speechtokenizer.model import SpeechTokenizer
    from train_prefix import AudioEncoder

    stage2 = _cpdsr_checkpoint_load(args.stage2_ckpt, map_location="cpu")
    stage2_args = stage2.get("args", {})
    if not stage2_args.get("full_ar") or not stage2_args.get("ar_only"):
        raise RuntimeError("Stage 3 requires the final full-AR, AR-only Stage 2 checkpoint")
    if not stage2_args.get("no_ar_prompt"):
        raise RuntimeError("Stage 3 requires the no-AR-prompt Stage 2 checkpoint")
    compressor_mode = str(stage2_args.get("compressor_mode", "legacy"))
    pblank_threshold = float(stage2_args.get("pblank_threshold", 0.95))

    frontend = Wav2VecFrontend(args.frontend_ckpt, device, unfreeze_top=0).eval()
    for parameter in frontend.parameters():
        parameter.requires_grad = False
    blank = int(frontend.model.config.pad_token_id)
    audio_encoder = AudioEncoder(out_dim=896).to(device).eval()
    audio_encoder.load_state_dict(stage2["audio_encoder"], strict=True)
    for parameter in audio_encoder.parameters():
        parameter.requires_grad = False

    backbone = ValleCTCBackbone(
        args.ar_ckpt, args.nar_ckpt, input_dim=896, lora_rank=0
    ).to(device)
    incompatible = backbone.load_state_dict(stage2["backbone_trainable"], strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"unexpected Stage 2 keys: {incompatible.unexpected_keys}")
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    for parameter in backbone.ar.parameters():
        parameter.requires_grad = True
    policy_parameters = [p for p in backbone.parameters() if p.requires_grad]
    backbone.train()
    backbone.nar.eval()
    backbone.nar_adapter.eval()

    codec = SpeechTokenizer.load_from_checkpoint(
        os.path.join(args.codec_dir, "config.json"),
        os.path.join(args.codec_dir, "SpeechTokenizer.pt"),
    ).to(device=device, dtype=torch.float32).eval()
    for parameter in codec.parameters():
        parameter.requires_grad = False
    token_cache = SpeechTokenCache(codec, args.token_cache, device)
    reward = WhisperWaveReward(
        args.reward_asr, args.whisper_cache, device, codec, backbone
    )

    dataset = PairDataset(args.manifest, drop_singletons=False)
    dataset.rows = [
        row
        for row in dataset.rows
        if len((row.get("text_norm") or row.get("text") or "").split())
        <= args.max_ref_words
    ]
    dataset.reindex()
    control = sum(
        speaker_id(row).split(":", 1)[-1].startswith(("FC", "MC"))
        for row in dataset.rows
    )
    dysarthric = len(dataset.rows) - control
    if not dataset.rows:
        raise RuntimeError("no training rows remain after max_ref_words filtering")
    if args.max_ref_words == 4 and (dysarthric == 0 or control == 0):
        raise RuntimeError(
            "expected both dysarthric and control TORGO rows after <=4-word "
            f"filtering, got {(dysarthric, control)}"
        )

    optimizer = torch.optim.AdamW(policy_parameters, lr=args.lr)
    stage2_sha256 = file_sha256(args.stage2_ckpt) if is_main else None
    step = 0
    last_path = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last_path):
        resume = _cpdsr_checkpoint_load(last_path, map_location="cpu")
        if resume.get("format") != "cpdsr_valle_grpo_fullar_v2":
            raise RuntimeError(
                f"cannot resume full-AR Stage 3 from format={resume.get('format')!r}"
            )
        backbone.ar.load_state_dict(resume["policy_ar"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        step = int(resume["step"])
    if args.smoke:
        args.steps = step + 2
        args.group_size = 2
        args.utts_per_step = 1
        args.save_every = 1
        args.log_every = 1

    if is_main:
        print(
            f"[data] total={len(dataset.rows)} dysarthric={dysarthric} control={control} "
            f"max_ref_words={args.max_ref_words}", flush=True
        )
        print(
            f"[policy] stage2_step={stage2.get('step')} full_ar=True "
            f"trainable={sum(p.numel() for p in policy_parameters)/1e6:.3f}M "
            f"group={args.group_size} world={world_size} reward=whisper-{args.reward_asr} "
            f"compressor={compressor_mode} eos_in_logp=True", flush=True
        )

    def checkpoint_payload(include_optimizer):
        payload = {
            "format": "cpdsr_valle_grpo_fullar_v2",
            "step": step,
            "policy_ar": {
                key: value.detach().cpu()
                for key, value in backbone.ar.state_dict().items()
            },
            "args": vars(args),
            "stage2_checkpoint": os.path.abspath(args.stage2_ckpt),
            "stage2_sha256": stage2_sha256,
            "stage2_step": int(stage2.get("step", -1)),
        }
        if include_optimizer:
            payload["optimizer"] = optimizer.state_dict()
        return payload

    if args.init_only:
        if is_main:
            torch.save(
                checkpoint_payload(include_optimizer=False),
                os.path.join(args.out, "step_0.pt"),
            )
            print("[save] step_0.pt", flush=True)
        if distributed:
            dist.barrier()
            dist.destroy_process_group()
        return

    rollout_log = open(
        os.path.join(args.out, f"rollouts_rank{rank}.jsonl"), "a", encoding="utf-8"
    )
    aggregate = {"reward": 0.0, "wer": 0.0, "best": 0.0, "length": 0.0, "eos": 0.0, "updates": 0}
    started = time.time()

    while not args.steps or step < args.steps:
        rng = random.Random(args.seed + rank * 1000003 + step * 9176)
        indices = [rng.randrange(len(dataset.rows)) for _ in range(args.utts_per_step)]
        optimizer.zero_grad(set_to_none=True)
        local_updates = 0
        step_records = []

        for row_index in indices:
            row = dataset.rows[row_index]
            prompt = dataset.prompt(row_index, deterministic=True)
            with torch.no_grad():
                condition, condition_mask, _, _ = build_condition(
                    [row], [], frontend, audio_encoder, device, blank,
                    compressor_mode=compressor_mode,
                    pblank_threshold=pblank_threshold,
                    include_prompt=False,
                )
                prompt_codes = token_cache.get(prompt["tgt"]).to(device).unsqueeze(1)
            rollouts = rollout_group(
                backbone, condition, condition_mask, args.group_size,
                args.temperature, args.top_k, args.top_p,
                args.min_tokens, args.max_tokens,
            )
            reference = row.get("text_norm") or row.get("text") or ""
            scores = reward.score_group(rollouts, prompt_codes, reference)
            rewards = np.asarray([item[0] for item in scores], dtype=np.float32)
            errors = np.asarray([item[1] for item in scores], dtype=np.float32)
            advantages = (rewards - rewards.mean()) / (rewards.std() + args.adv_eps)
            if rewards.std() >= 1e-6:
                for rollout, advantage in zip(rollouts, advantages):
                    log_prob = sequence_log_prob(
                        backbone,
                        condition,
                        condition_mask,
                        rollout.actions,
                        args.temperature,
                        args.top_k,
                        args.top_p,
                        args.min_tokens,
                    )
                    loss = -(float(advantage) * log_prob) / (
                        args.utts_per_step * args.group_size
                    )
                    loss.backward()
                    local_updates += 1
            record = {
                "step": step + 1,
                "rank": rank,
                "src": row["src"],
                "ref": reference,
                "rewards": rewards.tolist(),
                "wers": errors.tolist(),
                "hyps": [item[2] for item in scores],
                "lengths": [len(item.tokens) for item in rollouts],
                "terminated": [item.terminated for item in rollouts],
            }
            rollout_log.write(json.dumps(record) + "\n")
            rollout_log.flush()
            step_records.append(record)

        global_updates = torch.tensor(local_updates, device=device, dtype=torch.int32)
        if distributed:
            dist.all_reduce(global_updates, op=dist.ReduceOp.SUM)
        if int(global_updates.item()) > 0:
            if distributed:
                sync_gradients(policy_parameters, world_size)
            torch.nn.utils.clip_grad_norm_(policy_parameters, 1.0)
            optimizer.step()
        step += 1

        aggregate["reward"] += float(np.mean([np.mean(x["rewards"]) for x in step_records]))
        aggregate["wer"] += float(np.mean([np.mean(x["wers"]) for x in step_records]))
        aggregate["best"] += float(np.mean([np.max(x["rewards"]) for x in step_records]))
        aggregate["length"] += float(np.mean([np.mean(x["lengths"]) for x in step_records]))
        aggregate["eos"] += float(np.mean([np.mean(x["terminated"]) for x in step_records]))
        aggregate["updates"] += local_updates

        if step % args.log_every == 0:
            divisor = float(args.log_every)
            if is_main:
                print(
                    f"step {step} reward {aggregate['reward']/divisor:.4f} "
                    f"wer {aggregate['wer']/divisor:.4f} best_of_{args.group_size} "
                    f"{aggregate['best']/divisor:.4f} len {aggregate['length']/divisor:.1f} "
                    f"eos {aggregate['eos']/divisor:.3f} updates {aggregate['updates']/divisor:.1f} "
                    f"{divisor/max(time.time()-started, 1e-6):.3f}it/s", flush=True
                )
            aggregate = {"reward": 0.0, "wer": 0.0, "best": 0.0, "length": 0.0, "eos": 0.0, "updates": 0}
            started = time.time()

        if args.save_every and step % args.save_every == 0:
            if is_main:
                payload = checkpoint_payload(include_optimizer=True)
                torch.save(payload, last_path)
                torch.save(
                    {key: value for key, value in payload.items() if key != "optimizer"},
                    os.path.join(args.out, f"step_{step}.pt"),
                )
                print(f"[save] step_{step}.pt", flush=True)
            if distributed:
                dist.barrier()

    rollout_log.close()
    if is_main:
        print("[done]", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
