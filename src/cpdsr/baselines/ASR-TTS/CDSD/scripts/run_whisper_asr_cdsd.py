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

import argparse, json, os, random, unicodedata
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
import whisper
from peft import LoraConfig, inject_adapter_in_model

def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", str(s or "")).lower() if c.isalnum())

def audio(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(x).mean(1)
    return AF.resample(x, sr, 16000).numpy() if sr != 16000 else x.numpy()

def adapter(model, root):
    cfg = _cpdsr_json_load(open(os.path.join(root, "adapter_config.json"), encoding="utf-8"))
    lc = LoraConfig(r=int(cfg["r"]), lora_alpha=int(cfg["lora_alpha"]),
                    target_modules=list(cfg["target_modules"]),
                    lora_dropout=float(cfg["lora_dropout"]), bias="none")
    model = inject_adapter_in_model(lc, model, adapter_name="default")
    state = _cpdsr_checkpoint_load(os.path.join(root, "adapter.pt"), map_location="cpu")
    model.load_state_dict(state["adapter_state"], strict=False)
    return model

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--cache", required=True); ap.add_argument("--adapter", default="")
a = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
random.seed(0); np.random.seed(0); torch.manual_seed(0)
m = whisper.load_model("medium", download_root=a.cache, device="cuda")
if a.adapter: m = adapter(m, a.adapter)
m.eval(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
done = set()
if os.path.exists(a.out):
    for line in open(a.out, encoding="utf-8"):
        try: done.add(_cpdsr_json_loads(line)["tag"])
        except Exception: pass
mode = "a" if done else "w"
with open(a.out, mode, encoding="utf-8") as out:
    for i, line in enumerate(open(a.manifest, encoding="utf-8")):
        r=_cpdsr_json_loads(line); tag=str(r.get("tag") or f"cdsd_{i:06d}")
        if tag in done: continue
        try: hyp=norm(m.transcribe(audio(r["src"]), language="zh", task="transcribe", fp16=True, verbose=False)["text"]); err=""
        except Exception as e: hyp=""; err=repr(e)
        out.write(json.dumps({"tag":tag,"src":r["src"],"ref":norm(r.get("text_norm") or r.get("text")),
                              "asr_text":hyp,"speaker":str(r.get("speaker") or r.get("group") or "unknown"),"error":err},ensure_ascii=False)+"\n")
        out.flush()
        if (i+1)%25==0: print(f"transcribed={i+1}",flush=True)
