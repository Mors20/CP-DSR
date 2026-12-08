#!/usr/bin/env python3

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
import glob
import json
import os
import random
import re
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import jiwer
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
import whisper


PUNCT = re.compile(r"[^a-z0-9' ]+")
WS = re.compile(r"\s+")


def norm(text):
    text = str(text or "").lower().replace("-", " ")
    text = PUNCT.sub(" ", text)
    return WS.sub(" ", text).strip()


def load_audio(path, sample_rate=16000, pad_seconds=0.0):
    audio, got_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio).mean(dim=1)
    if got_rate != sample_rate:
        waveform = AF.resample(waveform, got_rate, sample_rate)
    result = waveform.numpy()
    if pad_seconds > 0:
        padding = np.zeros(round(sample_rate * pad_seconds), dtype=np.float32)
        result = np.concatenate([padding, result, padding])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recon_dir")
    ap.add_argument("--whisper_model", default="medium")
    ap.add_argument(
        "--download_root",
        default=_cpdsr_path('hf_cache/xdg/whisper'),
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pad_seconds", type=float, default=0.0)
    ap.add_argument("--expected_rows", type=int, default=361)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--strict_greedy",
        action="store_true",
        help="Disable Whisper's temperature fallback and decode at temperature 0.",
    )
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    metadata_paths = sorted(
        glob.glob(os.path.join(args.recon_dir, "metadata_step*.jsonl"))
    )
    if not metadata_paths:
        raise RuntimeError(f"No metadata in {args.recon_dir}")
    rows = [
        _cpdsr_json_loads(line)
        for line in open(metadata_paths[-1], encoding="utf-8")
        if line.strip()
    ]
    if args.expected_rows and len(rows) != args.expected_rows:
        raise RuntimeError(
            f"Expected {args.expected_rows} metadata rows, got {len(rows)}"
        )

    model = whisper.load_model(
        args.whisper_model,
        download_root=args.download_root,
        device=args.device,
    )
    buckets = defaultdict(lambda: [[], []])
    details = []
    missing = 0
    for index, row in enumerate(rows, 1):
        wav_path = os.path.join(args.recon_dir, row["tag"] + "_full.wav")
        if not os.path.isfile(wav_path):
            missing += 1
            continue
        audio = load_audio(wav_path, pad_seconds=args.pad_seconds)
        decode_options = {}
        if args.strict_greedy:
            decode_options["temperature"] = 0.0
        decoded = model.transcribe(
            audio,
            language="en",
            fp16=args.device.startswith("cuda"),
            verbose=False,
            **decode_options,
        )["text"]
        hyp = norm(decoded) or "<e>"
        ref = norm(row.get("ref")) or "<e>"
        group = str(row.get("group", "all"))
        buckets[group][0].append(ref)
        buckets[group][1].append(hyp)
        details.append(
            {
                "tag": row["tag"],
                "group": group,
                "ref": ref,
                "asr_text": row.get("asr_text", ""),
                "hyp": hyp,
            }
        )
        if index % 25 == 0:
            print(f"scored={index}/{len(rows)}", flush=True)

    summary = {}
    all_refs, all_hyps = [], []
    for group in sorted(buckets):
        refs, hyps = buckets[group]
        summary[group] = {"n": len(refs), "wer": jiwer.wer(refs, hyps)}
        all_refs.extend(refs)
        all_hyps.extend(hyps)
    summary["ALL"] = {
        "n": len(all_refs),
        "wer": jiwer.wer(all_refs, all_hyps),
        "missing": missing,
    }
    payload = {
        "configuration": {
            "whisper_model": args.whisper_model,
            "temperature": "openai-whisper default fallback schedule",
            "pad_seconds_each_side": args.pad_seconds,
            "seed": args.seed,
            "strict_greedy": args.strict_greedy,
        },
        "summary": summary,
        "details": details,
    }
    with open(args.out_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
