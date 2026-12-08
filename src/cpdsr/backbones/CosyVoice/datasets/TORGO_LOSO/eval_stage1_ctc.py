#!/usr/bin/env python3
"""Evaluate a LOSO Stage-1 frontend and emit per-utterance CTC predictions."""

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

import jiwer
import librosa
import torch
from transformers import Wav2Vec2Processor, WavLMForCTC


KEEP_RE = re.compile(r"[^a-z' ]+")


def norm(text):
    return " ".join(KEEP_RE.sub(" ", str(text).lower()).split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    processor = Wav2Vec2Processor.from_pretrained(args.model, local_files_only=True)
    model = WavLMForCTC.from_pretrained(args.model, local_files_only=True).cuda().eval()
    rows = [_cpdsr_json_loads(line) for line in open(args.manifest, encoding="utf-8") if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    references, hypotheses, records = [], [], []
    with torch.inference_mode():
        for index, row in enumerate(rows):
            audio, _ = librosa.load(row["src"], sr=16000, mono=True)
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            logits = model(
                input_values=inputs.input_values.cuda(),
                attention_mask=inputs.attention_mask.cuda(),
            ).logits
            prediction = processor.batch_decode(logits.argmax(-1))[0]
            reference = norm(row.get("text_norm") or row.get("text"))
            references.append(reference or "<e>")
            hypotheses.append(prediction or "<e>")
            records.append({
                "index": index, "src": row["src"], "speaker": row.get("speaker"),
                "reference": reference, "prediction": prediction,
            })
    metrics = {
        "count": len(rows), "wer": jiwer.wer(references, hypotheses),
        "cer": jiwer.cer(references, hypotheses),
    }
    with open(args.output, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with open(args.output + ".metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
