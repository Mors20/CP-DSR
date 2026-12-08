"""Render all utterances of ONE speaker using each utterance's OWN source wav as spk embedding.
Codec reproduced with the original per-row seeds (12000+i) so tokens match the val361 runs."""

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

import argparse, gc, json, os, random, re
import numpy as np
import torch
import common as C
from cosy_core import CosyTokenCache, load_cosy_components, HID, Wav2VecFrontend
from train_prefix import generate_prefix_tokens
from cosy_decode import load_cosy_full, decode_tokens
from infer_full import build_from_ckpt, load_eval_rows, safe_tag

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--speaker", required=True)          # e.g. M05
ap.add_argument("--out", required=True)
ap.add_argument("--cosy_root", required=True)
ap.add_argument("--cosy_model", required=True)
ap.add_argument("--token_cache", required=True)
ap.add_argument("--w2v_ckpt", default="")
ap.add_argument("--speech_sampling", type=int, default=25)
a = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

os.makedirs(a.out, exist_ok=True)
dev = "cuda"
ck = _cpdsr_checkpoint_load(a.ckpt, map_location="cpu")
step = int(ck.get("step", -1))
text_case = ck["args"].get("text_case", "lower") if isinstance(ck.get("args"), dict) else "lower"
cosy_lm, token_frontend = load_cosy_components(a.cosy_model, a.cosy_root, dev)
(model, audio_enc, frontend, blank, id2char, compress, *_r) = build_from_ckpt(cosy_lm, ck, dev, a.w2v_ckpt)
token_cache = CosyTokenCache(token_frontend, a.token_cache)
rows = load_eval_rows(a.manifest, token_cache, text_case)
sel = [(i, r) for i, r in enumerate(rows) if f"/TORGO/{a.speaker}/" in r["src"]]
print(f"[rows] {len(sel)} of {len(rows)} belong to {a.speaker}", flush=True)

records = []
for i, row in sel:
    random.seed(12000 + i); np.random.seed(12000 + i); torch.manual_seed(12000 + i)
    ref_tokens = token_cache.speech(row["tgt"])
    max_speech = min(560, max(40, int(len(ref_tokens) * 1.7 + 40)))
    min_speech = min(max_speech - 1, max(1, len(token_cache.text(row["text"])) * 2))
    ctc_text, speech_ids = generate_prefix_tokens(
        model, audio_enc, frontend, C.load_resample(row["src"], 16000).astype(np.float32),
        dev, blank, compress, id2char, max_speech, min_speech, speech_sampling=a.speech_sampling)
    records.append({"idx": i, "tag": safe_tag(i, row), "group": row["group"], "ref": row["ref"],
                    "gen_text": ctc_text, "src": row["src"], "pred_tokens": speech_ids})
    print(f"[gen {len(records)}/{len(sel)}] {records[-1]['tag']} ctc={ascii(ctc_text[:40])}", flush=True)

del model, frontend, audio_enc, token_frontend, token_cache
gc.collect(); torch.cuda.empty_cache()
cosy = load_cosy_full(a.cosy_model, a.cosy_root)
cosy.model.llm = None
meta = open(os.path.join(a.out, f"metadata_step{step}.jsonl"), "w", encoding="utf-8")
for n, rec in enumerate(records):
    outp = os.path.join(a.out, rec["tag"] + "_full.wav")
    if rec["pred_tokens"]:
        torch.manual_seed(20000 + rec["idx"]); np.random.seed(20000 + rec["idx"]); random.seed(20000 + rec["idx"])
        decode_tokens(cosy, rec["pred_tokens"], rec["src"], outp)   # OWN source as spk emb
    clean = {k: v for k, v in rec.items() if k != "pred_tokens"}
    clean["full_wav"] = outp; clean["spk_ref"] = rec["src"]
    print(json.dumps(clean, ensure_ascii=False), file=meta, flush=True)
    print(f"[decode {n+1}/{len(records)}] {rec['tag']}", flush=True)
meta.close()
print("[done]", a.out, flush=True)
