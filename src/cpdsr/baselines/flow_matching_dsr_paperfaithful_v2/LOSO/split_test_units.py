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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-root", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    rows = []
    for path in args.inputs:
        rows.extend(_cpdsr_json_loads(line) for line in open(path, encoding="utf-8") if line.strip())
    rows.sort(key=lambda record: int(record["_pf_idx"]))
    root = Path(args.output_root)
    for fold in ("F01", "M01", "M02", "M04"):
        selected = sorted((row for row in rows if row["_loso_fold"] == fold), key=lambda row: row["_fold_index"])
        expected = sum(1 for _ in open(root / fold / "test_manifest.jsonl", encoding="utf-8"))
        errors = sum(bool(row.get("error")) or not row.get("src_units") for row in selected)
        if len(selected) != expected or errors:
            raise RuntimeError({"fold": fold, "rows": len(selected), "expected": expected, "errors": errors})
        with (root / fold / "test_units.jsonl").open("w", encoding="utf-8") as output:
            for row in selected:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"fold": fold, "rows": len(selected), "errors": errors}))


if __name__ == "__main__":
    main()
