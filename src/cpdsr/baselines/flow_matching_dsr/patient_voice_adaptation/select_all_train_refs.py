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


SPEAKER_RE = re.compile(r"[/\\]((?:F|M|FC|MC)\d{2})[/\\]")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--existing", required=True)
    parser.add_argument("--output", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    refs = _cpdsr_json_load(open(args.existing, encoding="utf-8"))
    candidates = {}
    for line in open(args.manifest, encoding="utf-8"):
        row = _cpdsr_json_loads(line)
        match = SPEAKER_RE.search(row["src"])
        if not match or "wav_headMic" not in row["src"]:
            continue
        text = str(row.get("text_norm") or row.get("text") or "").strip()
        words = len(text.split())
        if not 5 <= words <= 20 or not Path(row["src"]).is_file():
            continue
        duration = sf.info(row["src"]).duration
        speaker = match.group(1)
        if duration > candidates.get(speaker, {}).get("duration", -1):
            candidates[speaker] = {
                "speaker": speaker, "text": text, "path": row["src"],
                "duration": duration, "words": words, "microphone": "headMic",
                "md5": hashlib.md5(Path(row["src"]).read_bytes()).hexdigest(),
            }
    refs.update(candidates)
    speakers = sorted({SPEAKER_RE.search(_cpdsr_json_loads(x)["src"]).group(1)
                       for x in open(args.manifest, encoding="utf-8")})
    missing = sorted(set(speakers) - set(refs))
    if missing:
        raise RuntimeError(f"Missing TRAIN references: {missing}")
    Path(args.output).write_text(json.dumps(refs, indent=2), encoding="utf-8")
    print(json.dumps({"speakers": speakers, "count": len(speakers)}, indent=2))


if __name__ == "__main__":
    main()
