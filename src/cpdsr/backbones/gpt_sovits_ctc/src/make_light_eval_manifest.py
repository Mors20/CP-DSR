#!/usr/bin/env python3
"""Select a deterministic, compact severity-balanced TORGO eval subset."""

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


def text_of(row):
    return str(row.get("text_norm") or row.get("text") or "").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target_words", type=int, default=6)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    with open(args.input, encoding="utf-8") as handle:
        rows = [_cpdsr_json_loads(line) for line in handle if line.strip()]
    selected = []
    used_text = set()
    for group in ("TORGO-mild", "TORGO-moderate", "TORGO-severe"):
        candidates = [row for row in rows if row.get("group") == group]
        candidates.sort(
            key=lambda row: (
                abs(len(text_of(row).split()) - args.target_words),
                row["src"],
            )
        )
        row = next(
            (candidate for candidate in candidates if text_of(candidate) not in used_text),
            candidates[0],
        )
        selected.append(row)
        used_text.add(text_of(row))
    with open(args.output, "w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    for row in selected:
        print(row["group"], text_of(row), row["src"], flush=True)


if __name__ == "__main__":
    main()
