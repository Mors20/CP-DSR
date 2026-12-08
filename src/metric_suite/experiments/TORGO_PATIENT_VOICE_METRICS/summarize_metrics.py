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
import csv
import json
from pathlib import Path

import numpy as np


def load(path):
    with open(path, encoding="utf-8") as f:
        rows = [_cpdsr_json_loads(line) for line in f if line.strip()]
    return {int(row["index"]): row for row in rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    root = Path(args.root)
    methods = sorted(path.parent.name for path in root.glob("*/metadata.jsonl"))
    per_rows, summary = [], []
    for method in methods:
        directory = root / method
        meta, utmos, sim, dppg = (load(directory / name) for name in
                                  ("metadata.jsonl", "utmos.jsonl", "speaker_similarity.jsonl", "dppg.jsonl"))
        if not all(set(table) == set(range(361)) for table in (meta, utmos, sim, dppg)):
            raise RuntimeError(f"{method}: metric indexes are not exactly 0..360")
        for index in range(361):
            row = {**meta[index], **utmos[index], **sim[index], **dppg[index]}
            per_rows.append(row)
        subset = per_rows[-361:]
        summary.append({
            "method": method, "count": 361,
            "utmos": float(np.mean([r["utmos"] for r in subset])),
            "speaker_similarity": float(np.mean([r["speaker_similarity"] for r in subset])),
            "dppg": float(np.mean([r["dppg"] for r in subset])),
            "dppg_gain": float(np.mean([r["dppg_gain"] for r in subset])),
        })
    fields = sorted({key for row in per_rows for key in row})
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(per_rows)
    Path(args.output_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    summary_csv = Path(args.output_json).with_suffix(".csv")
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
