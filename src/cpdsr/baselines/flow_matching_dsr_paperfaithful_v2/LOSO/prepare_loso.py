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


FOLDS = ("F01", "M01", "M02", "M04")


def rows(path):
    with Path(path).open(encoding="utf-8") as source:
        return [_cpdsr_json_loads(line) for line in source if line.strip()]


def audio_id(path):
    value = str(path).replace("\\", "/")
    for marker in ("/LibriTTS/", "/TORGO/"):
        if marker in value:
            return marker[1:] + value.split(marker, 1)[1]
    return value


def key(row):
    # The cached representation is extracted only from source speech; target
    # paths may differ across regenerated manifests without changing units.
    return audio_id(row["src"])


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-units", required=True)
    parser.add_argument("--extra-units", nargs="+", required=True)
    parser.add_argument("--loso-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    lookup = {key(record): record for record in rows(args.base_units)}
    for path in args.extra_units:
        lookup.update({key(record): record for record in rows(path)})
    loso = Path(args.loso_root)
    output = Path(args.output_root)
    all_tests = []
    for fold in FOLDS:
        train_manifest = rows(loso / fold / "train_stage2.jsonl")
        test = rows(loso / fold / "test.jsonl")
        converted, missing = [], []
        for record in train_manifest:
            unit_record = lookup.get(key(record))
            if unit_record is None:
                missing.append(key(record))
                continue
            merged = dict(record)
            merged["src_units"] = unit_record["src_units"]
            merged["_loso_fold"] = fold
            converted.append(merged)
        test_sources = {audio_id(record["src"]) for record in test}
        overlap = test_sources & {audio_id(record["src"]) for record in converted}
        audit = {
            "fold": fold,
            "train_rows": len(converted),
            "expected_train_rows": len(train_manifest),
            "missing_units": len(missing),
            "train_test_src_overlap": len(overlap),
            "test_rows": len(test),
        }
        if len(converted) != len(train_manifest) or missing or overlap:
            raise RuntimeError(audit)
        write(output / fold / "train_units.jsonl", converted)
        test_units = []
        for index, record in enumerate(test):
            unit_record = lookup.get(key(record))
            if unit_record is None:
                raise RuntimeError(f"missing test units: fold={fold} src={record['src']}")
            merged = {**record, "src_units": unit_record["src_units"], "_loso_fold": fold, "_fold_index": index}
            test_units.append(merged)
            all_tests.append(merged)
        write(output / fold / "test_manifest.jsonl", test)
        write(output / fold / "test_units.jsonl", test_units)
        (output / fold / "train_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit), flush=True)
    write(output / "all_tests.jsonl", all_tests)


if __name__ == "__main__":
    main()
