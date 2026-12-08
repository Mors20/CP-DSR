#!/usr/bin/env python3
"""Whisper-medium WER for a small GPT-SoVITS generation batch."""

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
import re
from collections import defaultdict

import jiwer
import librosa
import numpy as np
import soundfile as sf
import whisper


PUNCTUATION = re.compile(r"[^a-z0-9' ]+")
WHITESPACE = re.compile(r"\s+")


def normalize(text):
    text = str(text or "").lower().replace("-", " ")
    return WHITESPACE.sub(" ", PUNCTUATION.sub(" ", text)).strip()


def load_audio(path, sample_rate=16000):
    audio, source_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(1)
    if source_rate != sample_rate:
        audio = librosa.resample(
            audio, orig_sr=source_rate, target_sr=sample_rate
        )
    return np.asarray(audio, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--download_root", required=True)
    parser.add_argument("--model", default="medium")
    parser.add_argument("--device", default="cuda")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    with open(args.metadata, encoding="utf-8") as handle:
        rows = [_cpdsr_json_loads(line) for line in handle if line.strip()]
    model = whisper.load_model(
        args.model, device=args.device, download_root=args.download_root
    )
    details = []
    buckets = defaultdict(lambda: [[], []])
    for row in rows:
        reference = normalize(row.get("ref")) or "<e>"
        hypothesis = normalize(
            model.transcribe(
                load_audio(row["wav"]),
                language="en",
                fp16=args.device.startswith("cuda"),
                verbose=False,
            )["text"]
        ) or "<e>"
        group = str(row.get("group", "ALL"))
        buckets[group][0].append(reference)
        buckets[group][1].append(hypothesis)
        details.append(
            {
                "tag": row["tag"],
                "group": group,
                "ref": reference,
                "hyp": hypothesis,
                "wer": jiwer.wer(reference, hypothesis),
                "wav": row["wav"],
            }
        )
    all_refs, all_hyps = [], []
    summary = {}
    for group, (references, hypotheses) in sorted(buckets.items()):
        summary[group] = {"n": len(references), "wer": jiwer.wer(references, hypotheses)}
        all_refs.extend(references)
        all_hyps.extend(hypotheses)
    summary["ALL"] = {"n": len(all_refs), "wer": jiwer.wer(all_refs, all_hyps)}
    result = {"summary": summary, "details": details}
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
