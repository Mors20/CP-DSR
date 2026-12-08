#!/usr/bin/env python3
"""Train the CP-DSR continuous frontend against Amphion VALL-E V2 AR+NAR."""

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
import re
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from valle_ctc_model import ValleCTCBackbone, trainable_state_dict


PHONE_VOCAB_SIZE = 363
PHONE_CTC_BLANK = 363


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [_cpdsr_json_loads(line) for line in handle if line.strip()]


def load_wav(path, sample_rate=16000):
    wav, current_rate = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(1)
    if current_rate != sample_rate:
        wav = librosa.resample(wav, orig_sr=current_rate, target_sr=sample_rate)
    return np.asarray(wav, dtype=np.float32)


def speaker_id(row):
    parts = row["src"].replace("\\", "/").split("/")
    if "LibriTTS" in parts:
        position = max(i for i, part in enumerate(parts) if part == "LibriTTS")
        return "libri:" + parts[position + 2]
    for part in parts:
        if re.fullmatch(r"(?:F|M|FC|MC)\d{2}", part):
            return "torgo:" + part
    raise ValueError(f"cannot infer speaker: {row['src']}")


class PairDataset:
    def __init__(self, manifest, drop_singletons=True):
        self.rows = load_jsonl(manifest)
        self.by_speaker = {}
        for index, row in enumerate(self.rows):
            phones = row.get("phone_ids") or []
            if not phones or min(phones) < 0 or max(phones) >= PHONE_VOCAB_SIZE:
                raise ValueError(f"invalid phone_ids in {manifest}:{index + 1}")
            self.by_speaker.setdefault(speaker_id(row), []).append(index)
        if drop_singletons:
            self.rows = [
                row for row in self.rows if len(self.by_speaker[speaker_id(row)]) >= 2
            ]
            self.reindex()

    def reindex(self):
        self.by_speaker = {}
        for index, row in enumerate(self.rows):
            self.by_speaker.setdefault(speaker_id(row), []).append(index)

    def prompt(self, index, seed=0, deterministic=False):
        row = self.rows[index]
        choices = [
            candidate
            for candidate in self.by_speaker[speaker_id(row)]
            if self.rows[candidate]["src"] != row["src"]
        ]
        if not choices:
            raise ValueError(f"no distinct prompt for {row['src']}")
        chosen = choices[0] if deterministic else random.Random(seed + index * 1000003).choice(choices)
        return self.rows[chosen]


class SpeechTokenCache:
    def __init__(self, codec, cache_dir, device):
        self.codec = codec
        self.cache_dir = cache_dir
        self.device = device
        os.makedirs(cache_dir, exist_ok=True)

    @torch.no_grad()
    def get(self, wav_path):
        key = hashlib.sha1(os.path.abspath(wav_path).encode()).hexdigest()
        output = os.path.join(self.cache_dir, key + ".pt")
        if os.path.exists(output):
            return _cpdsr_checkpoint_load(output, map_location="cpu")["codes"].long()
        wav = torch.from_numpy(load_wav(wav_path)).to(self.device)[None, None]
        codes = self.codec.encode(wav)[:, 0].long().cpu()
        temporary = output + f".{os.getpid()}.tmp"
        torch.save({"wav": wav_path, "codes": codes}, temporary)
        os.replace(temporary, output)
        return codes


class GenCTCHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.projection = nn.Linear(hidden, PHONE_VOCAB_SIZE + 1)

    def forward(self, hidden):
        return self.projection(hidden)


def gen_ctc_loss(head, hidden, phone_ids):
    logits = head(hidden).log_softmax(-1).transpose(0, 1)
    targets = torch.as_tensor(phone_ids, device=hidden.device, dtype=torch.long)
    input_lengths = torch.full(
        (hidden.shape[0],), hidden.shape[1], device=hidden.device, dtype=torch.long
    )
    target_lengths = torch.full(
        (hidden.shape[0],), targets.numel(), device=hidden.device, dtype=torch.long
    )
    return F.ctc_loss(
        logits,
        targets,
        input_lengths,
        target_lengths,
        blank=PHONE_CTC_BLANK,
        zero_infinity=True,
    )


def build_condition(
    rows,
    prompts,
    frontend,
    audio_encoder,
    device,
    blank,
    compressor_mode="legacy",
    pblank_threshold=0.95,
    include_prompt=True,
):
    from train_prefix import compress_batch, encode_feats_ctc_probs

    input_rows = prompts + rows if include_prompt else rows
    audios = [load_wav(row["src"]) for row in input_rows]
    with torch.no_grad():
        feature, ctc_argmax, valid_lengths, pblank = encode_feats_ctc_probs(
            frontend, audios, device
        )
        compressed = compress_batch(
            feature,
            ctc_argmax,
            valid_lengths,
            blank,
            "frame_average" if compressor_mode == "legacy" else "blank_prob",
            pblank=pblank,
            blank_prob_threshold=pblank_threshold,
        )
    encoded = audio_encoder.encode_list(compressed, device)
    encoded = encoded[0] if isinstance(encoded, tuple) else encoded
    batch = len(rows)
    if include_prompt:
        sequences = [
            torch.cat([encoded[i], encoded[batch + i]], dim=0)
            for i in range(batch)
        ]
        prompt_lengths = [x.shape[0] for x in compressed[:batch]]
        target_lengths = [x.shape[0] for x in compressed[batch:]]
    else:
        sequences = encoded
        prompt_lengths = [0] * batch
        target_lengths = [x.shape[0] for x in compressed]
    max_length = max(sequence.shape[0] for sequence in sequences)
    condition = torch.zeros(batch, max_length, sequences[0].shape[-1], device=device)
    mask = torch.zeros(batch, max_length, device=device)
    for index, sequence in enumerate(sequences):
        condition[index, : sequence.shape[0]] = sequence
        mask[index, : sequence.shape[0]] = 1
    return condition, mask, prompt_lengths, target_lengths


def checkpoint_payload(step, audio_encoder, backbone, ctc_head, optimizer, args):
    return {
        "step": int(step),
        "audio_encoder": audio_encoder.state_dict(),
        "backbone_trainable": trainable_state_dict(backbone),
        "gen_ctc_head": ctc_head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }


@torch.no_grad()
def validate(
    dataset,
    count,
    frontend,
    audio_encoder,
    backbone,
    codec_cache,
    ctc_head,
    device,
    blank,
    ar_only=False,
    no_ar_prompt=False,
    compressor_mode="legacy",
    pblank_threshold=0.95,
):
    audio_encoder.eval()
    backbone.eval()
    ctc_head.eval()
    totals = {"ar": 0.0, "nar": 0.0, "ctc": 0.0, "ar_acc": 0.0, "nar_acc": 0.0}
    used = 0
    for index in range(min(int(count), len(dataset.rows))):
        row = dataset.rows[index]
        prompt = None if no_ar_prompt else dataset.prompt(index, deterministic=True)
        condition, mask, _, _ = build_condition(
            [row], [] if prompt is None else [prompt], frontend, audio_encoder,
            device, blank, compressor_mode=compressor_mode,
            pblank_threshold=pblank_threshold, include_prompt=not no_ar_prompt,
        )
        target_codes = codec_cache.get(row["tgt"]).to(device).unsqueeze(1)
        prompt_codes = (
            target_codes[:, :, :0]
            if prompt is None
            else codec_cache.get(prompt["tgt"]).to(device).unsqueeze(1)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ar = backbone.ar_loss(condition, mask, prompt_codes, target_codes)
            nar = None if ar_only else backbone.nar_loss(
                condition, mask, prompt_codes, target_codes
            )
            ctc = gen_ctc_loss(ctc_head, ar.prediction_hidden, row["phone_ids"])
        totals["ar"] += float(ar.loss)
        totals["nar"] += 0.0 if nar is None else float(nar.loss)
        totals["ctc"] += float(ctc)
        totals["ar_acc"] += ar.accuracy
        totals["nar_acc"] += 0.0 if nar is None else nar.accuracy
        used += 1
    audio_encoder.train()
    backbone.train()
    ctc_head.train()
    return {key: value / max(used, 1) for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpdsr_root", required=True)
    parser.add_argument("--amphion_root", required=True)
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)
    parser.add_argument("--frontend_ckpt", required=True)
    parser.add_argument("--ar_ckpt", required=True)
    parser.add_argument("--nar_ckpt", required=True)
    parser.add_argument("--codec_dir", required=True)
    parser.add_argument("--token_cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--lr_audio", type=float, default=2e-4)
    parser.add_argument("--lr_lora", type=float, default=2e-4)
    parser.add_argument("--lr_full_ar", type=float, default=1e-5)
    parser.add_argument("--lr_ctc", type=float, default=1e-3)
    parser.add_argument("--gen_ctc_weight", type=float, default=0.3)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--val_rows", type=int, default=32)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--ar_only", action="store_true")
    parser.add_argument("--full_ar", action="store_true")
    parser.add_argument("--no_ar_prompt", action="store_true")
    parser.add_argument(
        "--compressor_mode", choices=("legacy", "cjst_pblank"), default="legacy"
    )
    parser.add_argument("--pblank_threshold", type=float, default=0.95)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    sys.path[:0] = [args.cpdsr_root + "/core", args.cpdsr_root + "/stage2_prefix", args.amphion_root]
    from cosy_core import Wav2VecFrontend
    from train_prefix import AudioEncoder
    from models.codec.speechtokenizer.model import SpeechTokenizer

    train_set = PairDataset(args.train_manifest)
    val_set = PairDataset(args.val_manifest)
    frontend = Wav2VecFrontend(args.frontend_ckpt, device, unfreeze_top=0).eval()
    for parameter in frontend.parameters():
        parameter.requires_grad = False
    blank = int(frontend.model.config.pad_token_id)
    if blank != PHONE_CTC_BLANK:
        raise RuntimeError(f"expected phoneme CTC blank 363, got {blank}")
    audio_encoder = AudioEncoder(out_dim=896).to(device)
    if args.full_ar and not args.ar_only:
        raise ValueError("--full_ar currently requires --ar_only")
    if args.no_ar_prompt and not args.ar_only:
        raise ValueError("--no_ar_prompt currently requires --ar_only")
    backbone = ValleCTCBackbone(
        args.ar_ckpt,
        args.nar_ckpt,
        input_dim=896,
        lora_rank=0 if args.full_ar else 2,
    ).to(device)
    if args.full_ar:
        for parameter in backbone.ar.parameters():
            parameter.requires_grad = True
    if args.ar_only:
        for parameter in backbone.nar.parameters():
            parameter.requires_grad = False
        for parameter in backbone.nar_adapter.parameters():
            parameter.requires_grad = False
    ctc_head = GenCTCHead(backbone.hidden_size).to(device)
    codec = SpeechTokenizer.load_from_checkpoint(
        os.path.join(args.codec_dir, "config.json"),
        os.path.join(args.codec_dir, "SpeechTokenizer.pt"),
    ).to(device).eval()
    for parameter in codec.parameters():
        parameter.requires_grad = False
    codec_cache = SpeechTokenCache(codec, args.token_cache, device)

    trainable_backbone = [parameter for parameter in backbone.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": audio_encoder.parameters(), "base_lr": args.lr_audio},
            {
                "params": trainable_backbone,
                "base_lr": args.lr_full_ar if args.full_ar else args.lr_lora,
            },
            {"params": ctc_head.parameters(), "base_lr": args.lr_ctc},
        ],
        betas=(0.9, 0.98),
        weight_decay=0.01,
    )
    print(
        f"[data] train={len(train_set.rows)} val={len(val_set.rows)} "
        f"stage1={args.frontend_ckpt} blank={blank}", flush=True
    )
    print(
        f"[params] audio={sum(p.numel() for p in audio_encoder.parameters())/1e6:.2f}M "
        f"valle_trainable={sum(p.numel() for p in trainable_backbone)/1e6:.2f}M "
        f"ar_lora={len(backbone.ar_lora_names)} nar_lora={len(backbone.nar_lora_names)} "
        f"ar_only={args.ar_only} full_ar={args.full_ar} "
        f"no_ar_prompt={args.no_ar_prompt} compressor={args.compressor_mode} "
        f"pblank_threshold={args.pblank_threshold}",
        flush=True,
    )

    step = 0
    last_path = os.path.join(args.out, "last.pt")
    if args.resume and os.path.exists(last_path):
        state = _cpdsr_checkpoint_load(last_path, map_location="cpu")
        audio_encoder.load_state_dict(state["audio_encoder"])
        backbone.load_state_dict(state["backbone_trainable"], strict=False)
        ctc_head.load_state_dict(state["gen_ctc_head"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        print(f"[resume] step={step}", flush=True)

    if args.smoke:
        args.steps = step + 2
        args.grad_accum = 1
        args.log_every = 1
        args.eval_every = 1
        args.val_rows = 1
        args.save_every = 1

    def schedule(current):
        if current < args.warmup:
            return max(1e-4, current / max(1, args.warmup))
        return (args.warmup / max(current, 1)) ** 0.5

    order = list(range(len(train_set.rows)))
    micro = 0
    epoch = 0
    rolling = {key: 0.0 for key in ("ar", "nar", "ctc", "ar_acc", "nar_acc")}
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    while not args.steps or step < args.steps:
        epoch += 1
        random.Random(args.seed + epoch).shuffle(order)
        for index in order:
            if args.steps and step >= args.steps:
                break
            row = train_set.rows[index]
            prompt = None if args.no_ar_prompt else train_set.prompt(
                index, seed=args.seed + epoch * 100000 + micro
            )
            condition, condition_mask, prompt_lengths, target_lengths = build_condition(
                [row], [] if prompt is None else [prompt], frontend,
                audio_encoder, device, blank,
                compressor_mode=args.compressor_mode,
                pblank_threshold=args.pblank_threshold,
                include_prompt=not args.no_ar_prompt,
            )
            target_codes = codec_cache.get(row["tgt"]).to(device).unsqueeze(1)
            prompt_codes = (
                target_codes[:, :, :0]
                if prompt is None
                else codec_cache.get(prompt["tgt"]).to(device).unsqueeze(1)
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ar = backbone.ar_loss(condition, condition_mask, prompt_codes, target_codes)
                nar = None if args.ar_only else backbone.nar_loss(
                    condition, condition_mask, prompt_codes, target_codes
                )
                ctc = gen_ctc_loss(ctc_head, ar.prediction_hidden, row["phone_ids"])
                ramp = min(1.0, step / 1000.0)
                loss = ar.loss + args.gen_ctc_weight * ramp * ctc
                if nar is not None:
                    loss = loss + nar.loss
            (loss / args.grad_accum).backward()
            micro += 1
            rolling["ar"] += float(ar.loss)
            rolling["nar"] += 0.0 if nar is None else float(nar.loss)
            rolling["ctc"] += float(ctc)
            rolling["ar_acc"] += ar.accuracy
            rolling["nar_acc"] += 0.0 if nar is None else nar.accuracy
            if micro % args.grad_accum:
                continue
            scale = schedule(step + 1)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale
            norm = torch.nn.utils.clip_grad_norm_(
                list(audio_encoder.parameters()) + trainable_backbone + list(ctc_head.parameters()),
                1.0,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                denominator = args.log_every * args.grad_accum
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"step {step} ar {rolling['ar']/denominator:.4f} "
                    f"nar {rolling['nar']/denominator:.4f} ctc {rolling['ctc']/denominator:.4f} "
                    f"ar_acc {rolling['ar_acc']/denominator:.4f} "
                    f"nar_acc {rolling['nar_acc']/denominator:.4f} "
                    f"gnorm {float(norm):.3f} it_s {args.log_every/elapsed:.3f} "
                    f"prompt_cond={prompt_lengths[0]} target_cond={target_lengths[0]} "
                    f"prompt_codec={0 if prompt_codes is None else prompt_codes.shape[-1]} target_codec={target_codes.shape[-1]}",
                    flush=True,
                )
                rolling = {key: 0.0 for key in rolling}
                started = time.time()
            if step % args.save_every == 0:
                payload = checkpoint_payload(
                    step, audio_encoder, backbone, ctc_head, optimizer, args
                )
                torch.save(payload, last_path + ".tmp")
                os.replace(last_path + ".tmp", last_path)
                torch.save(payload, os.path.join(args.out, f"step_{step}.pt"))
            if step % args.eval_every == 0:
                metrics = validate(
                    val_set,
                    args.val_rows,
                    frontend,
                    audio_encoder,
                    backbone,
                    codec_cache,
                    ctc_head,
                    device,
                    blank,
                    ar_only=args.ar_only,
                    no_ar_prompt=args.no_ar_prompt,
                    compressor_mode=args.compressor_mode,
                    pblank_threshold=args.pblank_threshold,
                )
                print(f"[valid] step={step} {json.dumps(metrics, sort_keys=True)}", flush=True)

    torch.save(
        checkpoint_payload(step, audio_encoder, backbone, ctc_head, optimizer, args),
        last_path,
    )
    print(f"[done] step={step}", flush=True)


if __name__ == "__main__":
    main()
