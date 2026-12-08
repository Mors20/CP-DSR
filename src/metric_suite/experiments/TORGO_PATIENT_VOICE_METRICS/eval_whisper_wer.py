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
import json
import re
from pathlib import Path

import jiwer
import numpy as np
import torch
import torchaudio
import whisper


def normalize(text):
    text = re.sub(r"[^a-z0-9']+", " ", (text or "").lower())
    return " ".join(text.split())


def load_audio(path):
    waveform, sample_rate = torchaudio.load(path)
    waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    return waveform.squeeze(0).to(dtype=torch.float32).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--download-root", required=True)
    parser.add_argument("--device", default="cuda")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    model = whisper.load_model("medium", device=args.device, download_root=args.download_root)
    rows = [_cpdsr_json_loads(x) for x in open(args.metadata, encoding="utf-8") if x.strip()]
    results, refs, hyps = [], [], []
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            hypothesis = model.transcribe(load_audio(row["wav"]), language="en", temperature=0,
                                          fp16=args.device.startswith("cuda"))["text"]
            ref, hyp = normalize(row["text"]), normalize(hypothesis)
            score = float(jiwer.wer(ref, hyp))
            result = {"index": row["index"], "tag": row["tag"], "wer": score, "hypothesis": hypothesis}
            results.append(result); refs.append(ref); hyps.append(hyp)
            f.write(json.dumps(result, ensure_ascii=False) + "\n"); f.flush()
    if len(results) != 361: raise RuntimeError(f"Expected 361 rows, got {len(results)}")
    print(json.dumps({"count": 361, "micro_wer": float(jiwer.wer(refs, hyps)),
                      "mean_utterance_wer": float(np.mean([x["wer"] for x in results]))}, indent=2))


if __name__ == "__main__":
    main()
