#!/usr/bin/env python3
"""Generate a deterministic, speaker-balanced CDSD Stage-2 listening set."""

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
from types import SimpleNamespace

import torch

from cosy_core import CosyTokenCache, load_cosy_components, load_rows
from train_stage2_A_zh import (
    AudioEncoder,
    CDSDMandarinFrontend,
    CosyPrefixAR,
    sample_progress,
)


def balanced_subset(rows, count, seed):
    groups = {}
    for row in rows:
        groups.setdefault(str(row.get("speaker") or row.get("group")), []).append(row)
    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    selected = []
    keys = sorted(groups)
    while len(selected) < count:
        changed = False
        for key in keys:
            if groups[key] and len(selected) < count:
                selected.append(groups[key].pop())
                changed = True
        if not changed:
            break
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--speech-topk", type=int, default=1,
                        help="1 is deterministic greedy; values >1 enable CosyVoice sampling")
    parser.add_argument("--cosy-root", required=True)
    parser.add_argument("--cosy-model", required=True)
    parser.add_argument("--token-cache", required=True)
    parser.add_argument("--resume-samples", action="store_true")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    checkpoint = _cpdsr_checkpoint_load(args.checkpoint, map_location="cpu")
    saved = SimpleNamespace(**checkpoint["args"])

    cosy_lm, cosy_frontend = load_cosy_components(args.cosy_model, args.cosy_root, device)
    token_cache = CosyTokenCache(cosy_frontend, args.token_cache)
    rows = load_rows(args.manifest, token_cache, saved.min_dur, 0, True, text_case=saved.text_case)
    manifest_rows = [_cpdsr_json_loads(line) for line in open(args.manifest, encoding="utf-8")]
    metadata_by_src = {row["src"]: row for row in manifest_rows}
    for row in rows:
        metadata = metadata_by_src.get(row["src"], {})
        row.update({
            "speaker": metadata.get("speaker"),
            "group": metadata.get("group"),
            "utt_id": metadata.get("utt_id"),
        })
    rows = balanced_subset(rows, args.count, args.seed)
    if len(rows) != args.count:
        raise RuntimeError(f"requested {args.count} rows, selected {len(rows)}")
    with open(os.path.join(args.out, "selection.jsonl"), "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({
                "speaker": row.get("speaker"), "utt_id": row.get("utt_id"),
                "text": row.get("text"), "src": row.get("src"), "tgt": row.get("tgt"),
            }, ensure_ascii=False) + "\n")

    frontend = CDSDMandarinFrontend(saved.w2v_ckpt, device, unfreeze_top=0)
    blank = int(frontend.model.config.pad_token_id)
    with open(os.path.join(saved.w2v_ckpt, "vocab.json"), encoding="utf-8") as handle:
        id2char = {int(value): key for key, value in _cpdsr_json_load(handle).items()}
    audio_enc = AudioEncoder(
        frontend.out_dim, saved.audio_dim, saved.audio_layers,
        saved.audio_heads, saved.audio_ffn,
    ).to(device)
    audio_enc.load_state_dict(checkpoint["audio_enc"])
    model = CosyPrefixAR(
        cosy_lm, lora_r=saved.lora_r, lora_alpha=saved.lora_alpha,
        lora_dropout=saved.lora_dropout, grad_ckpt=False,
        prefix_noncausal=not saved.prefix_causal,
        train_text_head=saved.train_text_head,
        train_speech_head=saved.train_speech_head,
        full_ft=saved.full_ft,
    ).to(device)
    model.load_trainable_state_dict(checkpoint["model"])
    del cosy_lm

    inference_args = SimpleNamespace(**vars(saved))
    inference_args.out = args.out
    inference_args.cosy_root = args.cosy_root
    inference_args.cosy_model = args.cosy_model
    inference_args.sample_count = args.count
    inference_args.sample_max_speech = max(560, saved.sample_max_speech)
    inference_args.sample_speech_topk = args.speech_topk
    inference_args.resume_samples = args.resume_samples
    # This is an inference output slot, independent of training progress.
    output_slot = 0
    sample_progress(
        output_slot, rows, model, audio_enc, frontend, token_cache,
        inference_args, device, blank, id2char, {"cosy": None}, alpha_head=None,
    )

    generated = os.path.join(args.out, "progress_samples", f"step_{output_slot:06d}")
    records_path = os.path.join(generated, "samples.jsonl")
    records = [_cpdsr_json_loads(line) for line in open(records_path, encoding="utf-8")]
    import soundfile as sf
    assert len(records) == len(rows), (len(records), len(rows))
    for record, row in zip(records, rows):
        assert record['src'] == row['src'], record
        if record.get('error') or not record.get('pred_wav'):
            raise RuntimeError(f"Incomplete generation: {record}")
        if sf.info(record['pred_wav']).frames <= 0:
            raise RuntimeError(f"Empty generated audio: {record['pred_wav']}")
    listening = os.path.join(args.out, "listening_set")
    os.makedirs(listening, exist_ok=True)
    with open(os.path.join(listening, "metadata.jsonl"), "w", encoding="utf-8") as jsonl, open(
        os.path.join(listening, "README.txt"), "w", encoding="utf-8"
    ) as readme:
        readme.write("index\tspeaker\tutt_id\ttext\tsource\treconstruction\n")
        for record, row in zip(records, rows):
            index = int(record["index"])
            tag = f"{index:03d}_{row.get('speaker', 'unknown')}_{row.get('utt_id', record['tag'])}"
            source_name = tag + "_source.wav"
            recon_name = tag + "_recon.wav"
            shutil.copy2(row["src"], os.path.join(listening, source_name))
            if record.get("pred_wav"):
                shutil.copy2(record["pred_wav"], os.path.join(listening, recon_name))
            output = {
                "index": index,
                "speaker": row.get("speaker"),
                "utt_id": row.get("utt_id"),
                "text": row.get("text"),
                "source_wav": source_name,
                "recon_wav": recon_name if record.get("pred_wav") else None,
                "frontend_ctc_text": record.get("pred_text_ctc"),
                "error": record.get("error"),
            }
            jsonl.write(json.dumps(output, ensure_ascii=False) + "\n")
            readme.write(
                f"{index:03d}\t{row.get('speaker')}\t{row.get('utt_id')}\t{row.get('text')}\t"
                f"{source_name}\t{output['recon_wav'] or ''}\n"
            )


if __name__ == "__main__":
    main()
