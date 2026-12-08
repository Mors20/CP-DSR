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
import re
from pathlib import Path


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [_cpdsr_json_loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--native", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    canonical, native = rows(args.manifest), rows(args.native)
    if len(canonical) != 361 or len(native) != 361:
        raise RuntimeError(f"Expected 361 canonical/native rows, got {len(canonical)}/{len(native)}")
    by_source = {}
    for item in native:
        source = item.get("src") or item.get("source")
        if not source or source in by_source:
            raise RuntimeError(f"Missing or duplicate native source: {source}")
        by_source[source] = item
    normalized = []
    for index, item in enumerate(canonical):
        native_item = by_source.get(item["src"])
        if native_item is None:
            raise RuntimeError(f"No native result for {item['src']}")
        wav = native_item.get("wav") or native_item.get("full_wav") or native_item.get("output_wav")
        if not wav or not Path(wav).is_file():
            raise FileNotFoundError(wav or f"row {index}")
        match = re.search(r"/TORGO/([^/]+)/", item["src"])
        normalized.append({
            "index": index, "tag": native_item.get("tag", f"{index:04d}"), "method": args.method,
            "speaker": match.group(1) if match else "unknown", "wav": wav, "src": item["src"],
            "clean": item["tgt"], "text": item.get("text_norm") or item.get("text") or "",
            "speaker_ref": native_item.get("speaker_ref") or native_item.get("spk_ref"),
        })
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        for item in normalized: f.write(json.dumps(item, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
