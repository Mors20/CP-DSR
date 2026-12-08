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
    return (
        audio_id(row["src"]),
        Path(str(row["tgt"])).name,
        " ".join(str(row.get("text_norm") or row.get("text") or "").upper().split()),
    )


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--libri-cache", required=True)
    parser.add_argument("--torgo-cache", required=True)
    parser.add_argument("--extra-manifest", required=True)
    parser.add_argument("--extra-cache", required=True)
    parser.add_argument("--loso-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    base = rows(args.base_manifest)
    cached = {}
    for path in (args.libri_cache, args.torgo_cache):
        for record in rows(path):
            if "error" in record or not record.get("src_token") or not record.get("tgt_token"):
                raise RuntimeError(f"invalid cached row in {path}: {record.get('index')}")
            cached[int(record["index"])] = record
    if len(cached) != len(base):
        raise RuntimeError(f"cache/base mismatch: {len(cached)} != {len(base)}")
    lookup = {}
    for index, record in enumerate(base):
        if index not in cached:
            raise RuntimeError(f"missing cache index {index}")
        lookup[key(record)] = cached[index]
    extra_manifest = rows(args.extra_manifest)
    extra_cache = {int(record["index"]): record for record in rows(args.extra_cache)}
    if len(extra_manifest) != len(extra_cache):
        raise RuntimeError(f"extra cache mismatch: {len(extra_manifest)} != {len(extra_cache)}")
    for index, record in enumerate(extra_manifest):
        if index not in extra_cache:
            raise RuntimeError(f"missing extra cache index {index}")
        lookup[key(record)] = extra_cache[index]

    output_root = Path(args.output_root)
    loso_root = Path(args.loso_root)
    for fold in FOLDS:
        manifest = rows(loso_root / fold / "train_stage2.jsonl")
        test = rows(loso_root / fold / "test.jsonl")
        test_sources = {audio_id(record["src"]) for record in test}
        libri, torgo, missing = [], [], []
        train_sources = set()
        for record in manifest:
            cached_record = lookup.get(key(record))
            if cached_record is None:
                missing.append(key(record))
                continue
            copied = dict(cached_record, src=record["src"])
            copied["text_norm"] = record.get("text_norm") or record.get("text") or ""
            train_sources.add(audio_id(record["src"]))
            (torgo if "/TORGO/" in str(record["src"]) else libri).append(copied)
        overlap = train_sources & test_sources
        expected_torgo = sum(1 for _ in (loso_root / fold / "train_stage3.jsonl").open(encoding="utf-8"))
        audit = {
            "fold": fold,
            "manifest_rows": len(manifest),
            "libri_rows": len(libri),
            "torgo_rows": len(torgo),
            "expected_torgo_rows": expected_torgo,
            "missing_cache_rows": len(missing),
            "train_test_src_overlap": len(overlap),
            "test_rows": len(test),
        }
        if len(libri) + len(torgo) != len(manifest) or len(torgo) != expected_torgo or missing or overlap:
            raise RuntimeError(audit)
        destination = output_root / fold
        write_jsonl(destination / "train_libri.jsonl", libri)
        write_jsonl(destination / "train_torgo.jsonl", torgo)
        (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
