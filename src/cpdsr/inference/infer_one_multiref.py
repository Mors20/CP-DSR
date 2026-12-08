"""One utterance, one codec (reproduced with the original per-row seed), N speaker refs."""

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

import argparse, json, os, random
import numpy as np
import torch
import common as C
from cosy_core import CosyTokenCache, load_cosy_components, load_rows, HID, Wav2VecFrontend
from train_prefix import AudioEncoder, CosyPrefixAR, generate_prefix_tokens
from cosy_decode import load_cosy_full, decode_tokens
from infer_full import build_from_ckpt, load_eval_rows

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--manifest", required=True)
ap.add_argument("--row_index", type=int, required=True)   # 0-based index in val manifest
ap.add_argument("--refs", required=True)                   # json: {label: wav_path}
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
i = a.row_index
row = rows[i]
print(f"[row {i}] src={row['src']} ref='{row['ref']}'", flush=True)
random.seed(12000 + i); np.random.seed(12000 + i); torch.manual_seed(12000 + i)
ref_tokens = token_cache.speech(row["tgt"])
max_speech = min(560, max(40, int(len(ref_tokens) * 1.7 + 40)))
min_speech = min(max_speech - 1, max(1, len(token_cache.text(row["text"])) * 2))
ctc_text, speech_ids = generate_prefix_tokens(
    model, audio_enc, frontend, C.load_resample(row["src"], 16000).astype(np.float32),
    dev, blank, compress, id2char, max_speech, min_speech, speech_sampling=a.speech_sampling)
print(f"[gen] ctc='{ctc_text}' tokens={len(speech_ids)}/{len(ref_tokens)}", flush=True)

del model, frontend, audio_enc, token_frontend, token_cache
import gc; gc.collect(); torch.cuda.empty_cache()
cosy = load_cosy_full(a.cosy_model, a.cosy_root)
cosy.model.llm = None
refs = _cpdsr_json_load(open(a.refs, encoding="utf-8"))
manifest_out = []
for label, wav in refs.items():
    outp = os.path.join(a.out, f"{label}.wav")
    torch.manual_seed(20000 + i); np.random.seed(20000 + i); random.seed(20000 + i)
    decode_tokens(cosy, speech_ids, wav, outp)
    manifest_out.append({"label": label, "emb_wav": wav, "out": outp})
    print(f"[decode] {label} <- {wav}", flush=True)
json.dump({"row": i, "src": row["src"], "ref_text": row["ref"], "ctc": ctc_text,
           "renders": manifest_out}, open(os.path.join(a.out, "index.json"), "w"), indent=1)
print("[done]", a.out, flush=True)
