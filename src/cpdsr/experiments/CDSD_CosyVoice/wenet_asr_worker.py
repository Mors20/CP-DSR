#!/usr/bin/env python3
"""Persistent JSON-lines worker for the official WeNet WenetSpeech Conformer."""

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
import sys
import traceback
from contextlib import redirect_stdout

DEVICE = os.environ.get("WENET_DEVICE", "cpu")
if DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HOME", os.path.join(os.path.dirname(__file__), "wenet_home"))

def main():
    with redirect_stdout(sys.stderr):
        import wenet
        model_ref = os.environ.get("WENET_MODEL_DIR", "wenetspeech")
        model = wenet.load_model(model_ref, device=DEVICE)
    print(json.dumps({"ready": True, "model": model_ref, "device": DEVICE}), flush=True)
    for line in sys.stdin:
        try:
            request = _cpdsr_json_loads(line)
            hypotheses = [model.transcribe(path).text for path in request["paths"]]
            print(json.dumps({"hyps": hypotheses}, ensure_ascii=False), flush=True)
        except Exception as error:
            print(json.dumps({
                "error": type(error).__name__,
                "message": str(error),
                "trace": traceback.format_exc(),
            }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
