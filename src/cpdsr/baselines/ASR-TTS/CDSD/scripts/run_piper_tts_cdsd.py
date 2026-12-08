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

import argparse, json, os, wave
from pathlib import Path

import numpy as np
import soundfile as sf
from piper import PiperVoice, SynthesisConfig

ap = argparse.ArgumentParser()
ap.add_argument("--asr", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--shard-id", type=int, default=0)
ap.add_argument("--num-shards", type=int, default=1)
ap.add_argument("--metadata")
a = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

rows = [_cpdsr_json_loads(x) for x in open(a.asr, encoding="utf-8") if x.strip()]
selected = [(i, row) for i, row in enumerate(rows) if i % a.num_shards == a.shard_id]
root = Path(a.out)
root.mkdir(parents=True, exist_ok=True)
model = Path(a.model).resolve()
download_dir = model.parent.parent  # contains the archived local g2pW/ directory
assert (download_dir / "g2pW" / "g2pw.onnx").is_file(), download_dir
v = PiperVoice.load(
    model,
    config_path=str(model) + ".json",
    use_cuda=False,
    download_dir=download_dir,
)
cfg = SynthesisConfig(length_scale=1.0, noise_scale=.667, noise_w_scale=.8)
metadata = Path(a.metadata) if a.metadata else root / f"metadata.shard{a.shard_id}.jsonl"

with metadata.open("w", encoding="utf-8") as f:
    for done, (_, row) in enumerate(selected, 1):
        wav = root / (row["tag"] + "_full.wav")
        text = row.get("asr_text", "")
        err = ""
        try:
            if not wav.is_file() or wav.stat().st_size < 128:
                temp = wav.with_name("." + wav.name + ".tmp")
                if text:
                    with wave.open(str(temp), "wb") as w:
                        v.synthesize_wav(text, w, syn_config=cfg)
                else:
                    sf.write(temp, np.zeros(5512, dtype=np.float32), 22050, format="WAV")
                os.replace(temp, wav)
        except Exception as exc:
            err = repr(exc)
            sf.write(wav, np.zeros(5512, dtype=np.float32), 22050)
        f.write(json.dumps({**row, "full_wav": str(wav), "tts_error": err}, ensure_ascii=False) + "\n")
        f.flush()
        if done % 100 == 0:
            print(f"shard={a.shard_id} processed={done}/{len(selected)}", flush=True)
