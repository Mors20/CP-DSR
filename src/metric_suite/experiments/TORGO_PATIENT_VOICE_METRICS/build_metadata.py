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


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [_cpdsr_json_loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description="Build canonical metric metadata and fail on missing/duplicate tags.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--wav-dir", help="Generated wav directory; omit for original source")
    parser.add_argument("--output", required=True)
    parser.add_argument("--path-from", default=_cpdsr_path(''))
    parser.add_argument("--path-to", default=_cpdsr_path(''))
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    def resolve(path):
        return path.replace(args.path_from, args.path_to, 1) if path.startswith(args.path_from) else path

    rows = read_jsonl(args.manifest)
    if len(rows) != 361:
        raise RuntimeError(f"Canonical manifest must contain 361 rows, got {len(rows)}")
    output_rows, seen = [], set()
    wav_dir = Path(args.wav_dir) if args.wav_dir else None
    for index, row in enumerate(rows):
        src, tgt = resolve(row["src"]), resolve(row["tgt"])
        sid_match = re.search(r"[/\\]TORGO[/\\]([^/\\]+)[/\\]", src)
        sid = sid_match.group(1) if sid_match else "unknown"
        tag = row.get("tag") or f"{index:04d}_{sid}_{Path(src).stem}"
        if tag in seen:
            tag = f"{index:04d}_{tag}"
        seen.add(tag)
        if wav_dir:
            choices = [wav_dir / f"{tag}.wav", wav_dir / f"{tag}_full.wav", wav_dir / f"{index:04d}.wav"]
            wav = next((str(path) for path in choices if path.is_file()), None)
            if wav is None:
                matches = list(wav_dir.glob(f"*{Path(src).stem}*.wav"))
                wav = str(matches[0]) if len(matches) == 1 else None
        else:
            wav = src
        if not wav or not Path(wav).is_file():
            raise FileNotFoundError(f"Missing output for row {index}: tag={tag}, src={src}")
        output_rows.append({
            "index": index, "tag": tag, "method": args.method, "speaker": sid,
            "wav": wav, "src": src, "clean": tgt,
            "text": row.get("text_norm") or row.get("text") or "",
        })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in output_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(output_rows)} rows to {out}")


if __name__ == "__main__":
    main()
