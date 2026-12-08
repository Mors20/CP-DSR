#!/usr/bin/env python3
"""Persistent Jasper greedy ASR worker for GRPO reward.

Protocol: {"paths": [...]} -> {"hyps": [...]} per JSONL line.
"""

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)

import json
import os
import re
import sys
import tempfile
import traceback

import librosa
import soundfile as sf

DEFAULT_NEMO = _cpdsr_path('models/stt_en_jasper10x5dr.nemo')
TMP = tempfile.mkdtemp(prefix="jasper_worker_")
KEEP = re.compile(r"[^a-z' ]+")
WS = re.compile(r"\s+")


def norm(text):
    return WS.sub(" ", KEEP.sub(" ", str(text or "").lower())).strip()


def trim(wav_path):
    y, _ = librosa.load(wav_path, sr=16000)
    yt, _ = librosa.effects.trim(y, top_db=30)
    if len(yt) < 400:
        yt = y
    out = os.path.join(TMP, os.path.basename(wav_path))
    sf.write(out, yt, 16000)
    return out


def main():
    protocol_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    import nemo.collections.asr as na

    nemo_path = os.environ.get("JASPER_NEMO", DEFAULT_NEMO)
    batch = int(os.environ.get("JASPER_BATCH", "32"))
    model = na.models.EncDecCTCModel.restore_from(nemo_path, map_location="cpu")
    model.eval()
    print(json.dumps({"ready": True}), file=protocol_out, flush=True)

    for line in sys.stdin:
        try:
            paths = _cpdsr_json_loads(line).get("paths") or []
            hyps = model.transcribe(paths2audio_files=[trim(p) for p in paths], batch_size=batch)
            print(json.dumps({"hyps": [norm(h) for h in hyps]}), file=protocol_out, flush=True)
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "error": type(exc).__name__,
                        "message": str(exc),
                        "trace": traceback.format_exc(),
                    }
                ),
                file=protocol_out,
                flush=True,
            )


if __name__ == "__main__":
    main()
