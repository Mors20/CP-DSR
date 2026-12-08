#!/usr/bin/env python3
"""Generate held-out TORGO samples from a VALL-E Stage-3 GRPO checkpoint."""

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
import os
import random
import shutil
import sys

import numpy as np
import soundfile as sf
import torch

from train_valle_ctc_stage2 import (
    SpeechTokenCache,
    build_condition,
    load_jsonl,
    speaker_id,
)
from valle_ctc_model import ValleCTCBackbone, inject_lora


def select_rows(rows, count):
    buckets = {}
    group_order = []
    for row in rows:
        group = row.get("group", "unknown")
        if group not in buckets:
            buckets[group] = []
            group_order.append(group)
        buckets[group].append(row)

    selected = []
    index = 0
    while len(selected) < count:
        added = False
        for group in group_order:
            if index < len(buckets[group]):
                selected.append(buckets[group][index])
                added = True
                if len(selected) == count:
                    return selected
        if not added:
            break
        index += 1
    return selected


def find_prompt(row, train_rows):
    identity = speaker_id(row)
    candidates = [
        candidate
        for candidate in train_rows
        if speaker_id(candidate) == identity and candidate["src"] != row["src"]
    ]
    if not candidates:
        raise RuntimeError(f"no training prompt for {identity}")
    return candidates[0]


def copy_audio(source, destination):
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpdsr_root", required=True)
    parser.add_argument("--amphion_root", required=True)
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--fixed_reference_manifest", default="")
    parser.add_argument("--test_manifest", required=True)
    parser.add_argument("--frontend_ckpt", required=True)
    parser.add_argument("--ar_ckpt", required=True)
    parser.add_argument("--nar_ckpt", required=True)
    parser.add_argument("--codec_dir", required=True)
    parser.add_argument("--stage2_ckpt", required=True)
    parser.add_argument("--stage3_ckpt", required=True)
    parser.add_argument("--token_cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=800)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--nar_condition_mode",
        choices=("ctc", "zero", "empty", "shuffled"),
        default="ctc",
    )
    parser.add_argument("--decode_rvq0_only", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    sys.path[:0] = [
        args.cpdsr_root + "/core",
        args.cpdsr_root + "/stage2_prefix",
        args.amphion_root,
    ]
    from cosy_core import Wav2VecFrontend
    from models.codec.speechtokenizer.model import SpeechTokenizer
    from train_prefix import AudioEncoder

    os.makedirs(args.out, exist_ok=True)
    train_rows = load_jsonl(args.train_manifest)
    fixed_rows = load_jsonl(args.fixed_reference_manifest) if args.fixed_reference_manifest else []
    if args.fixed_reference_manifest and len(fixed_rows) != 1:
        raise ValueError("fixed reference must contain exactly one training-side row")
    selected_rows = select_rows(load_jsonl(args.test_manifest), args.samples)
    indexed_rows = list(enumerate(selected_rows))[args.start_index : args.end_index]

    frontend = Wav2VecFrontend(args.frontend_ckpt, device, unfreeze_top=0).eval()
    blank = int(frontend.model.config.pad_token_id)
    state = _cpdsr_checkpoint_load(args.stage2_ckpt, map_location="cpu")
    stage3 = _cpdsr_checkpoint_load(args.stage3_ckpt, map_location="cpu")
    stage3_format = stage3.get("format")
    if stage3_format not in {
        "cpdsr_valle_grpo_v1",
        "cpdsr_valle_grpo_fullar_v2",
    }:
        raise RuntimeError("not a CP-DSR VALL-E GRPO checkpoint")
    checkpoint_args = state.get("args", {})
    full_ar = bool(checkpoint_args.get("full_ar", False))
    no_ar_prompt = bool(checkpoint_args.get("no_ar_prompt", False))
    compressor_mode = str(checkpoint_args.get("compressor_mode", "legacy"))
    pblank_threshold = float(checkpoint_args.get("pblank_threshold", 0.95))
    if compressor_mode not in {"legacy", "cjst_pblank"}:
        raise RuntimeError(f"unsupported checkpoint compressor_mode={compressor_mode!r}")
    print(
        f"[checkpoint] step={state.get('step', -1)} full_ar={full_ar} "
        f"no_ar_prompt={no_ar_prompt} compressor={compressor_mode} "
        f"pblank_threshold={pblank_threshold}",
        flush=True,
    )
    audio_encoder = AudioEncoder(out_dim=896).to(device).eval()
    backbone = ValleCTCBackbone(
        args.ar_ckpt,
        args.nar_ckpt,
        input_dim=896,
        lora_rank=0 if full_ar else 2,
    ).to(device)
    audio_encoder.load_state_dict(state["audio_encoder"], strict=True)
    incompatible = backbone.load_state_dict(state["backbone_trainable"], strict=False)
    unexpected = list(incompatible.unexpected_keys)
    if unexpected:
        raise RuntimeError(f"unexpected checkpoint keys: {unexpected}")
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    stage3_args = stage3.get("args", {})
    if stage3_format == "cpdsr_valle_grpo_fullar_v2":
        backbone.ar.load_state_dict(stage3["policy_ar"], strict=True)
    else:
        inject_lora(
            backbone.ar,
            rank=int(stage3_args.get("lora_rank", 8)),
            alpha=int(stage3_args.get("lora_alpha", 16)),
            dropout=0.0,
        )
        incompatible = backbone.load_state_dict(stage3["policy_lora"], strict=False)
        if incompatible.unexpected_keys:
            raise RuntimeError(f"unexpected Stage-3 keys: {incompatible.unexpected_keys}")
    backbone.eval()

    codec = SpeechTokenizer.load_from_checkpoint(
        os.path.join(args.codec_dir, "config.json"),
        os.path.join(args.codec_dir, "SpeechTokenizer.pt"),
    ).to(device=device, dtype=torch.float32).eval()
    cache = SpeechTokenCache(codec, args.token_cache, device)
    sample_rate = int(getattr(codec, "sample_rate", 16000))
    metadata = os.path.join(args.out, "metadata.jsonl")
    existing = {}
    if os.path.exists(metadata):
        with open(metadata, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = _cpdsr_json_loads(line)
                    existing[record["tag"]] = record
    records = []

    for index, row in indexed_rows:
        tag = f"{index:02d}_{row.get('group', 'unknown')}_{speaker_id(row).split(':')[-1]}"
        generated = os.path.join(args.out, tag + "_generated.wav")
        if tag in existing and os.path.exists(generated):
            records.append(existing[tag])
            print(f"[skip] {tag}", flush=True)
            continue
        prompt = fixed_rows[0] if fixed_rows else find_prompt(row, train_rows)
        condition, mask, prompt_condition_lengths, target_condition_lengths = build_condition(
            [row], [] if no_ar_prompt else [prompt], frontend, audio_encoder,
            device, blank, compressor_mode=compressor_mode,
            pblank_threshold=pblank_threshold, include_prompt=not no_ar_prompt,
        )
        nar_prompt_codes = cache.get(prompt["tgt"]).to(device).unsqueeze(1)
        ar_prompt_codes = (
            nar_prompt_codes[:, :, :0] if no_ar_prompt else nar_prompt_codes
        )
        if no_ar_prompt:
            assert prompt_condition_lengths == [0]
            assert ar_prompt_codes.shape[-1] == 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rvq0 = backbone.generate_ar(
                condition,
                mask,
                ar_prompt_codes,
                max_new_tokens=args.max_new_tokens,
                min_new_tokens=5,
                temperature=args.temperature,
            )
            if args.decode_rvq0_only:
                codes = rvq0.unsqueeze(0)
            else:
                nar_condition = condition
                nar_mask = mask
                if args.nar_condition_mode == "zero":
                    nar_condition = torch.zeros_like(condition)
                elif args.nar_condition_mode == "empty":
                    nar_condition = condition[:, :0]
                    nar_mask = mask[:, :0]
                elif args.nar_condition_mode == "shuffled":
                    nar_condition = condition.flip(1)
                    nar_mask = mask.flip(1)
                codes = backbone.generate_nar(
                    nar_condition, nar_mask, nar_prompt_codes, rvq0
                )
        with torch.autocast("cuda", enabled=False):
            waveform = codec.decode(codes)
        waveform = waveform.detach().float().cpu().squeeze().numpy()
        sf.write(generated, waveform, sample_rate)
        copy_audio(row["src"], os.path.join(args.out, tag + "_source.wav"))
        copy_audio(row["tgt"], os.path.join(args.out, tag + "_reference.wav"))
        copy_audio(prompt["tgt"], os.path.join(args.out, tag + "_prompt.wav"))
        record = {
            "tag": tag,
            "group": row.get("group"),
            "speaker": speaker_id(row),
            "text": row.get("text_norm") or row.get("text"),
            "ref": row.get("text_norm") or row.get("text"),
            "wav": generated,
            "source": row["src"],
            "reference": row["tgt"],
            "prompt_source": prompt["src"],
            "prompt_reference": prompt["tgt"],
            "prompt_condition_length": prompt_condition_lengths[0],
            "target_condition_length": target_condition_lengths[0],
            "prompt_codec_length": int(ar_prompt_codes.shape[-1]),
            "ar_prompt_codec_length": int(ar_prompt_codes.shape[-1]),
            "nar_prompt_codec_length": int(nar_prompt_codes.shape[-1]),
            "generated_cb0_length": int(rvq0.shape[-1]),
            "generated_samples": int(waveform.shape[-1]),
            "generated_seconds": float(waveform.shape[-1] / sample_rate),
            "sample_rate": sample_rate,
            "checkpoint_step": int(stage3.get("step", -1)),
            "stage2_checkpoint_step": int(state.get("step", -1)),
            "no_ar_prompt": no_ar_prompt,
            "compressor_mode": compressor_mode,
            "pblank_threshold": pblank_threshold,
            "nar_condition_mode": args.nar_condition_mode,
            "decode_rvq0_only": bool(args.decode_rvq0_only),
            "seed": int(args.seed),
        }
        records.append(record)
        with open(metadata, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    temporary = metadata + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, metadata)
    print(f"[done] samples={len(records)} metadata={metadata}", flush=True)


if __name__ == "__main__":
    main()
