#!/usr/bin/env python3

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)

import json
import os
from pathlib import Path


ROOT = Path(
    _cpdsr_path('CP-DSR')
)
OLD = ROOT / "baselines/flow_matching_dsr_paperfaithful_v2/LOSO/artifacts"
CURRENT = ROOT / "datasets/TORGO/loso/severe_allmic_nodev"
OUTPUT = OLD / "headmic_test_units"


def canonical(path):
    return os.path.realpath(path)


def load(path):
    with path.open(encoding="utf-8") as handle:
        return [_cpdsr_json_loads(line) for line in handle if line.strip()]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {}
    for fold in ("F01", "M01", "M02", "M04"):
        current = [
            row
            for row in load(CURRENT / fold / "test.jsonl")
            if row.get("mic") == "headMic"
        ]
        old_units = load(OLD / fold / "test_units.jsonl")
        by_src = {canonical(row["src"]): row for row in old_units}
        selected = []
        missing = []
        for index, manifest_row in enumerate(current):
            unit_row = by_src.get(canonical(manifest_row["src"]))
            if unit_row is None:
                missing.append(manifest_row["src"])
                continue
            merged = dict(unit_row)
            for key in ("src", "tgt", "text", "text_norm", "speaker", "group", "mic"):
                if key in manifest_row:
                    merged[key] = manifest_row[key]
            merged["_fold_index"] = index
            merged["_loso_fold"] = fold
            selected.append(merged)
        errors = sum(not row.get("src_units") or bool(row.get("error")) for row in selected)
        if missing or errors or len(selected) != len(current):
            raise RuntimeError(
                {"fold": fold, "expected": len(current), "selected": len(selected),
                 "missing": missing[:5], "errors": errors}
            )
        out = OUTPUT / f"{fold}.jsonl"
        temp = out.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8") as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(temp, out)
        report[fold] = {"rows": len(selected), "missing": 0, "errors": 0}
    report_path = OUTPUT / "audit.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
