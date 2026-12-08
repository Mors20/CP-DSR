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
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--speechmos-src", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    sys.path.insert(0, args.speechmos_src)
    from speechmos.utmos22.strong.model import UTMOS22Strong
    model = UTMOS22Strong()
    model.load_state_dict(_cpdsr_checkpoint_load(args.checkpoint, map_location="cpu"))
    model = model.to(args.device).eval()
    rows = [_cpdsr_json_loads(x) for x in open(args.metadata, encoding="utf-8") if x.strip()]
    scores = []
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f, torch.inference_mode():
        for row in rows:
            wav, sr = torchaudio.load(row["wav"])
            wav = wav.mean(0, keepdim=True)
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            score = float(model(wav.to(args.device), 16000).item())
            scores.append(score)
            f.write(json.dumps({"index": row["index"], "tag": row["tag"], "utmos": score}) + "\n")
    if len(scores) != 361:
        raise RuntimeError(f"Expected 361 scores, got {len(scores)}")
    print(json.dumps({"count": len(scores), "utmos": float(np.mean(scores))}, indent=2))


if __name__ == "__main__":
    main()
