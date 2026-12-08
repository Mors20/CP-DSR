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
import hashlib
import json
import os
import shutil


def cache_name(path):
    return hashlib.sha1(path.encode("utf-8")).hexdigest() + ".npy"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source-cache", required=True)
    parser.add_argument("--output-cache", required=True)
    parser.add_argument("--current-root", required=True)
    parser.add_argument("--legacy-root", default=_cpdsr_path(''))
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    targets = set()
    with open(args.manifest, encoding="utf-8") as handle:
        for line in handle:
            row = _cpdsr_json_loads(line)
            targets.add(row["tgt"])

    os.makedirs(args.output_cache, exist_ok=True)
    counts = {"targets": len(targets), "already_present": 0, "linked": 0, "copied": 0, "missing": 0}
    for target in sorted(targets):
        output = os.path.join(args.output_cache, cache_name(target))
        if os.path.isfile(output):
            counts["already_present"] += 1
            continue
        legacy = target
        if target.startswith(args.current_root):
            legacy = args.legacy_root + target[len(args.current_root):]
        source = os.path.join(args.source_cache, cache_name(legacy))
        if not os.path.isfile(source):
            counts["missing"] += 1
            continue
        try:
            os.link(source, output)
            counts["linked"] += 1
        except OSError:
            shutil.copy2(source, output)
            counts["copied"] += 1

    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
