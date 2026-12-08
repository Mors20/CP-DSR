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
    parser.add_argument("--expected_rows", type=int, default=361)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    root = Path(args.run_dir)
    asr_rows = read_jsonl(root / "asr_pred.jsonl")
    metadata = read_jsonl(root / "piper_recon" / "metadata_step_asrtts.jsonl")
    wavs = list((root / "piper_recon").glob("*_full.wav"))
    expected = args.expected_rows
    if len(asr_rows) != expected or len(metadata) != expected or len(wavs) != expected:
        raise RuntimeError(
            f"incomplete run: asr={len(asr_rows)} metadata={len(metadata)} wav={len(wavs)}"
        )
    asr_errors = [row for row in asr_rows if row.get("error")]
    tts_errors = [row for row in metadata if row.get("tts_error")]
    if asr_errors or tts_errors:
        raise RuntimeError(f"inference errors: asr={len(asr_errors)} tts={len(tts_errors)}")
    scores = _cpdsr_json_loads((root / "reconstruction_score.json").read_text(encoding="utf-8"))
    if scores["summary"]["ALL"].get("missing") != 0:
        raise RuntimeError("scorer reports missing waveforms")
    print(
        json.dumps(
            {
                "asr_rows": len(asr_rows),
                "metadata_rows": len(metadata),
                "wavs": len(wavs),
                "errors": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
