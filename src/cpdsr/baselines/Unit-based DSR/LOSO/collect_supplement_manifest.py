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


def rows(path):
    return [_cpdsr_json_loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def audio_id(path):
    value = str(path).replace("\\", "/")
    for marker in ("/LibriTTS/", "/TORGO/"):
        if marker in value:
            return marker[1:] + value.split(marker, 1)[1]
    return value


def key(row):
    return audio_id(row["src"]), Path(str(row["tgt"])).name, " ".join(str(row.get("text_norm") or row.get("text") or "").upper().split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-manifest", required=True)
    parser.add_argument("--loso-root", required=True)
    parser.add_argument("--output", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    known = {key(row) for row in rows(args.base_manifest)}
    selected = {}
    root = Path(args.loso_root)
    for fold in ("F01", "M01", "M02", "M04"):
        for name in ("train_stage2.jsonl", "test.jsonl"):
            for row in rows(root / fold / name):
                if key(row) not in known:
                    selected[key(row)] = row
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as target:
        for identity in sorted(selected):
            target.write(json.dumps(selected[identity], ensure_ascii=False) + "\n")
    print(json.dumps({"base_keys": len(known), "supplement_rows": len(selected), "output": str(output)}))


if __name__ == "__main__":
    main()
