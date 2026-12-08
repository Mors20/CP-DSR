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
import re
from pathlib import Path

import soundfile as sf

SPEAKERS = ("F01", "F03", "F04", "M01", "M02", "M03", "M04", "M05")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [_cpdsr_json_loads(line) for line in f if line.strip()]


def speaker(path):
    match = re.search(r"[/\\]TORGO[/\\]([^/\\]+)[/\\]", path)
    return match.group(1) if match else None


def words(text):
    return re.findall(r"[A-Za-z0-9']+", text or "")


def md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--path-from", default=_cpdsr_path(''))
    parser.add_argument("--path-to", default=_cpdsr_path(''))
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    def resolve(path):
        return path.replace(args.path_from, args.path_to, 1) if path.startswith(args.path_from) else path

    test_sources = {str(Path(resolve(row["src"])).resolve()) for row in read_jsonl(args.test_manifest)}
    candidates = {sid: {} for sid in SPEAKERS}
    for row in read_jsonl(args.train_manifest):
        src = resolve(row["src"])
        sid = speaker(src)
        text = row.get("text_norm") or row.get("text") or ""
        count = len(words(text))
        if sid not in candidates or not 5 <= count <= 20 or src in candidates[sid]:
            continue
        path = Path(src)
        if not path.is_file() or str(path.resolve()) in test_sources:
            continue
        try:
            info = sf.info(str(path))
            duration = info.frames / info.samplerate
        except Exception:
            continue
        if not 1.5 <= duration <= 20.0:
            continue
        mic = "headMic" if "headmic" in src.lower() else ("arrayMic" if "arraymic" in src.lower() else "unknown")
        candidates[sid][src] = {
            "speaker": sid,
            "text": text,
            "path": src,
            "duration": duration,
            "words": count,
            "microphone": mic,
        }

    selected = {}
    for sid in SPEAKERS:
        pool = list(candidates[sid].values())
        if not pool:
            raise RuntimeError(f"No valid TRAIN reference for {sid}")
        head = [item for item in pool if item["microphone"] == "headMic"]
        item = max(head or pool, key=lambda x: (x["duration"], x["words"], x["path"]))
        item["md5"] = md5(item["path"])
        selected[sid] = item

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(selected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(selected, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
