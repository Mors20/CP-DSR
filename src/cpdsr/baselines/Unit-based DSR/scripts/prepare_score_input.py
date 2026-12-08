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

import json
import os
from pathlib import Path

import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    args = _cpdsr_argument_resolver(p.parse_args(), anchor=__file__)
    root = Path(args.eval_dir)
    out = root / "score_input"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for shard in sorted(root.glob("metadata.shard*.jsonl")):
        with shard.open(encoding="utf-8") as f:
            rows.extend(_cpdsr_json_loads(line) for line in f if line.strip())
    rows.sort(key=lambda row: row["index"])
    prepared = []
    for row in rows:
        tag = f"tokan_{row['index']:04d}"
        link = out / f"{tag}_full.wav"
        source = Path(row["wav"])
        if not link.exists():
            os.symlink(source, link)
        prepared.append({
            "tag": tag, "ref": row["text_norm"], "group": row["group"],
            "src": row["src"], "emitted_tokens": row.get("emitted_tokens"),
        })
    with (out / "metadata_step_tokansft.jsonl").open("w", encoding="utf-8") as f:
        for row in prepared:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    print(f"prepared={len(prepared)} output={out}")


if __name__ == "__main__":
    main()
