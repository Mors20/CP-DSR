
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
import re
from collections import defaultdict

import jiwer
import soundfile as sf
import torch
import torchaudio.functional as audio_functional
import whisper


PUNCTUATION = re.compile(r"[^a-z0-9' ]+")
WHITESPACE = re.compile(r"\s+")


def normalize(text):
    text = str(text or "").lower().replace("-", " ")
    return WHITESPACE.sub(" ", PUNCTUATION.sub(" ", text)).strip()


def load_audio(path, sample_rate=16000):
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio).mean(dim=1)
    if source_rate != sample_rate:
        waveform = audio_functional.resample(waveform, source_rate, sample_rate)
    return waveform.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reconstruction_dir")
    parser.add_argument("--whisper-model", default="medium")
    parser.add_argument("--download-root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-json", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    metadata_paths = sorted(
        glob.glob(os.path.join(args.reconstruction_dir, "metadata_step*.jsonl"))
    )
    if not metadata_paths:
        raise RuntimeError("No metadata_step*.jsonl")
    with open(metadata_paths[-1], encoding="utf-8") as handle:
        rows = [_cpdsr_json_loads(line) for line in handle]
    model = whisper.load_model(
        args.whisper_model, download_root=args.download_root, device=args.device
    )

    buckets = defaultdict(lambda: [[], []])
    details = []
    missing = 0
    for row in rows:
        wav_path = os.path.join(
            args.reconstruction_dir, f"{row['tag']}_full.wav"
        )
        if not os.path.isfile(wav_path):
            missing += 1
            continue
        hypothesis = normalize(
            model.transcribe(
                load_audio(wav_path),
                language="en",
                fp16=args.device.startswith("cuda"),
                verbose=False,
            )["text"]
        ) or "<e>"
        reference = normalize(row.get("ref")) or "<e>"
        group = str(row.get("group", "ALL"))
        buckets[group][0].append(reference)
        buckets[group][1].append(hypothesis)
        details.append(
            {
                "tag": row["tag"],
                "group": group,
                "ref": reference,
                "hyp": hypothesis,
            }
        )

    summary = {}
    all_references = []
    all_hypotheses = []
    for group in sorted(buckets):
        references, hypotheses = buckets[group]
        all_references.extend(references)
        all_hypotheses.extend(hypotheses)
        summary[group] = {
            "n": len(references),
            "wer": jiwer.wer(references, hypotheses),
        }
    summary["ALL"] = {
        "n": len(all_references),
        "wer": jiwer.wer(all_references, all_hypotheses),
        "missing": missing,
    }
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(
            {"summary": summary, "details": details},
            handle,
            indent=2,
            ensure_ascii=False,
        )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
