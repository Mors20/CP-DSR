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
from collections import defaultdict

import jiwer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asr_jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--expected_rows", type=int, default=361)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    rows = [
        _cpdsr_json_loads(line)
        for line in open(args.asr_jsonl, encoding="utf-8")
        if line.strip()
    ]
    if args.expected_rows and len(rows) != args.expected_rows:
        raise RuntimeError(f"Expected {args.expected_rows} ASR rows, got {len(rows)}")
    buckets = defaultdict(lambda: [[], []])
    for row in rows:
        ref = row.get("ref") or "<e>"
        hyp = row.get("asr_text") or "<e>"
        group = str(row.get("group", "all"))
        buckets[group][0].append(ref)
        buckets[group][1].append(hyp)
    refs, hyps = [], []
    summary = {}
    for group in sorted(buckets):
        group_refs, group_hyps = buckets[group]
        refs.extend(group_refs)
        hyps.extend(group_hyps)
        summary[group] = {"n": len(group_refs), "wer": jiwer.wer(group_refs, group_hyps)}
    summary["ALL"] = {"n": len(refs), "wer": jiwer.wer(refs, hyps)}
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
