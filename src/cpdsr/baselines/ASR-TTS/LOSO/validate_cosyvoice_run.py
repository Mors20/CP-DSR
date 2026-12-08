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
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [_cpdsr_json_loads(line) for line in handle if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--expected_rows", required=True, type=int)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    root = Path(args.run_dir)
    asr = read_jsonl(root / "asr_pred.jsonl")
    metadata = read_jsonl(root / "cosyvoice_recon" / "metadata_step_asrtts.jsonl")
    wavs = list((root / "cosyvoice_recon").glob("*_full.wav"))
    errors = sum(bool(row.get("error")) for row in asr)
    errors += sum(bool(row.get("tts_error")) for row in metadata)
    counts = (len(asr), len(metadata), len(wavs))
    if counts != (args.expected_rows,) * 3 or errors:
        raise RuntimeError(f"incomplete run: counts={counts}, errors={errors}")
    score = _cpdsr_json_loads((root / "reconstruction_score.json").read_text())
    if score["summary"]["ALL"].get("missing") != 0:
        raise RuntimeError("scorer reports missing waveforms")
    print(json.dumps({"rows": args.expected_rows, "errors": 0, "missing": 0}))


if __name__ == "__main__":
    main()
