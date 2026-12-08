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

import soundfile as sf


def torgo_key(path):
    value = str(path).replace("\\", "/")
    marker = "/TORGO/"
    if marker not in value:
        raise ValueError(f"Not a TORGO path: {path}")
    return value.split(marker, 1)[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-units", required=True)
    parser.add_argument("--pseudo-dir", required=True)
    parser.add_argument("--output", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    canonical = Path(__file__).resolve().parents[3] / "protocols/torgo_utterance/train.jsonl"
    from collections import Counter
    expected = Counter(_cpdsr_json_loads(line)["src"] for line in canonical.open() if line.strip())
    accepted = Counter()
    pseudo = {}
    for path in sorted(Path(args.pseudo_dir).glob("metadata_shard*.jsonl")):
        for line in path.open(encoding="utf-8"):
            row = _cpdsr_json_loads(line)
            wav = Path(row["wav"])
            if not row.get("tts_error") and wav.is_file():
                pseudo[torgo_key(row["src"])] = str(wav)

    counts = {"libri": 0, "torgo": 0}
    rows = []
    for line in open(args.base_units, encoding="utf-8"):
        row = _cpdsr_json_loads(line)
        if accepted[row["src"]] >= expected[row["src"]]:
            continue
        accepted[row["src"]] += 1
        if "/TORGO/" in row["src"]:
            key = torgo_key(row["src"])
            if key not in pseudo:
                raise RuntimeError(f"Missing pseudo-target for {row['src']}")
            row["tgt"] = pseudo[key]
            info = sf.info(row["tgt"])
            row["tgt_dur"] = info.frames / info.samplerate
            counts["torgo"] += 1
        else:
            row["tgt"] = row["src"]
            # The base unit manifest already contains the verified duration.
            # Avoid reopening 134k CPFS files just to recover the same value.
            if "tgt_dur" not in row:
                info = sf.info(row["tgt"])
                row["tgt_dur"] = info.frames / info.samplerate
            counts["libri"] += 1
        rows.append(row)

    if accepted != expected:
        raise ValueError("Extract units for the complete canonical train manifest")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), **counts}, indent=2))


if __name__ == "__main__":
    main()
