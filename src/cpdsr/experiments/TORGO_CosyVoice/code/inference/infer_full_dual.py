"""Release inference: generate held-out reconstructions from a stage-2 prefix checkpoint.

Per utterance writes: {tag}_src.wav, {tag}_target.wav (ref-token Flow/HiFT ceiling),
{tag}_full.wav (our reconstruction); and metadata_step{N}.jsonl with gen_text = the frozen
frontend's greedy CTC transcription (the "content extraction" analog of an AR pred_text).
Generation protocol: speech_sampling=25, max_speech=min(560,ref*1.7+40).
Supports both shipping configs: A (frozen frontend, frame_average) and Dpure (CIF +
alpha_head/alpha_ctx, unfrozen frontend via --w2v_ckpt override of a reconstructed dir).
"""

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

import argparse, gc, json, os, random, re, time
import numpy as np
import torch

import common as C
from cosy_core import (
    CosyTokenCache, load_cosy_components, load_rows, HID, Wav2VecFrontend,
)
from train_prefix import (
    AudioEncoder, CosyPrefixAR, generate_prefix_tokens, AlphaHead, AlphaHeadCtx,
)
from cosy_decode import (
    load_cosy_full, decode_tokens, read_audio_16k, write_wav,
)


def ckarg(d, k, default):
    return d.get(k, default) if isinstance(d, dict) else default


def safe_tag(index, row):
    group = str(row.get("group", "torgo")).lower().replace("torgo-", "torgo_")
    stem = os.path.splitext(os.path.basename(row["src"]))[0]
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(row.get("ref", ""))).strip("_")[:24].lower()
    return f"{index:03d}_{group}_{stem}_{text or 'utt'}"


def build_from_ckpt(cosy_lm, ck, dev, w2v_override=""):
    a = ck["args"]
    # PREFIX frontend is always wav2vec stage-1 (soft prefix == best prefix-only model).
    _w2v = w2v_override or a["w2v_ckpt"]
    print(f"[frontend] {_w2v}", flush=True)
    frontend = Wav2VecFrontend(_w2v, dev, unfreeze_top=0)
    blank = int(frontend.model.config.pad_token_id)
    with open(os.path.join(_w2v, "vocab.json"), encoding="utf-8") as f:
        id2char = {int(v): k for k, v in _cpdsr_json_load(f).items()}
    audio_enc = AudioEncoder(frontend.out_dim, a["audio_dim"], a["audio_layers"],
                             a["audio_heads"], a["audio_ffn"], HID).to(dev)
    audio_enc.load_state_dict(ck["audio_enc"]); audio_enc.eval()
    mem_proj = aux_ctc_head = mem_frontend = seg_fusion = None
    alpha_head = None
    if a.get("alpha_head", 0) and "alpha_head" in ck:
        if a.get("alpha_ctx", 0):
            alpha_head = AlphaHeadCtx(frontend.out_dim, int(frontend.model.config.vocab_size), blank,
                                      use_anchor=bool(a.get("alpha_anchor", 1))).to(dev)
            print("[frontend] D2: context-aware alpha head loaded (anchor=%s)" % a.get("alpha_anchor", 1), flush=True)
        else:
            alpha_head = AlphaHead(frontend.out_dim).to(dev)
            print("[frontend] D: independent alpha head loaded", flush=True)
        alpha_head.load_state_dict(ck["alpha_head"]); alpha_head.eval()
    model = CosyPrefixAR(cosy_lm, lora_r=a["lora_r"], lora_alpha=a["lora_alpha"],
                         lora_dropout=0.0, grad_ckpt=False,
                         prefix_noncausal=not a.get("prefix_causal", False),
                         full_ft=a.get("full_ft", False)).to(dev)
    model.load_trainable_state_dict(ck["model"]); model.eval()
    return (model, audio_enc, frontend, blank, id2char,
            a.get("compress", "frame_average"), mem_proj, aux_ctc_head, mem_frontend, seg_fusion, alpha_head)


def load_eval_rows(manifest, token_cache, text_case):
    rows = load_rows(manifest, token_cache, min_dur=0.4, limit_rows=0,
                     trust_manifest=True, text_case=text_case)
    raw = {}
    with open(manifest, encoding="utf-8") as h:
        for line in h:
            it = _cpdsr_json_loads(line)
            raw[it["src"]] = it
    for row in rows:
        src = raw[row["src"]]
        row["group"] = src.get("group", "torgo")
        row["ref"] = src.get("text_norm") or src.get("text") or row["text"]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cosy_root", required=True)
    ap.add_argument("--cosy_model", required=True)
    ap.add_argument("--token_cache", required=True)
    ap.add_argument("--max_speech", type=int, default=560)
    ap.add_argument("--speech_sampling", type=int, default=25)
    ap.add_argument("--w2v_ckpt", default="", help="override frontend dir (e.g. */frontend_adapted for unfrozen B/C)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--spk_ref_map", default="")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    spk_ref = _cpdsr_json_load(open(args.spk_ref_map)) if args.spk_ref_map else {}
    def spk_of(_src):
        _m = re.search(r"/TORGO/([^/]+)/", _src)
        return _m.group(1) if _m else None

    os.makedirs(args.out, exist_ok=True)
    dev = "cuda"
    ck = _cpdsr_checkpoint_load(args.ckpt, map_location="cpu")
    step = int(ck.get("step", -1))
    text_case = ckarg(ck.get("args", {}), "text_case", "lower")
    print(f"[ckpt] {args.ckpt}", flush=True)

    cosy_lm, token_frontend = load_cosy_components(args.cosy_model, args.cosy_root, dev)
    (model, audio_enc, frontend, blank, id2char, compress,
     mem_proj, aux_ctc_head, mem_frontend, seg_fusion, alpha_head) = build_from_ckpt(cosy_lm, ck, dev, args.w2v_ckpt)
    token_cache = CosyTokenCache(token_frontend, args.token_cache)
    rows = load_eval_rows(args.manifest, token_cache, text_case)
    if args.limit:
        rows = rows[: args.limit]
    print(f"[rows] {len(rows)} compress={compress} sampling={args.speech_sampling}", flush=True)

    records = []
    for i, row in enumerate(rows):
        random.seed(12000 + i); np.random.seed(12000 + i); torch.manual_seed(12000 + i)
        ref_tokens = token_cache.speech(row["tgt"])
        max_speech = min(args.max_speech, max(40, int(len(ref_tokens) * 1.7 + 40)))
        min_speech = min(max_speech - 1, max(1, len(token_cache.text(row["text"])) * 2))
        t0 = time.time()
        ctc_text, speech_ids = generate_prefix_tokens(
            model, audio_enc, frontend, C.load_resample(row["src"], 16000).astype(np.float32),
            dev, blank, compress, id2char, max_speech, min_speech,
            speech_sampling=args.speech_sampling,
            alpha_head=alpha_head,
        )
        records.append({
            "idx": i, "tag": safe_tag(i, row), "group": row["group"], "ref": row["ref"],
            "gen_text": ctc_text, "src": row["src"], "tgt": row["tgt"],
            "pred_len": len(speech_ids), "ref_len": len(ref_tokens), "step": step,
            "pred_tokens": speech_ids, "ref_tokens": ref_tokens,
        })
        print(f"[gen {i+1}/{len(rows)}] {records[-1]['tag']} ctc={ascii(ctc_text[:40])} "
              f"speech={len(speech_ids)}/{len(ref_tokens)} {time.time()-t0:.1f}s", flush=True)

    del model, frontend, audio_enc, token_frontend, token_cache
    gc.collect(); torch.cuda.empty_cache()

    cosy = load_cosy_full(args.cosy_model, args.cosy_root)
    cosy.model.llm = None
    d_piper = os.path.join(args.out, "piper"); d_patient = os.path.join(args.out, "patient")
    os.makedirs(d_piper, exist_ok=True); os.makedirs(d_patient, exist_ok=True)
    mp = open(os.path.join(d_piper, f"metadata_step{step}.jsonl"), "w", encoding="utf-8")
    mq = open(os.path.join(d_patient, f"metadata_step{step}.jsonl"), "w", encoding="utf-8")
    for i, rec in enumerate(records):
        tag = rec["tag"]
        _sid = spk_of(rec["src"]); _emb = spk_ref.get(_sid, rec["tgt"])
        w_piper = os.path.join(d_piper, f"{tag}_full.wav")
        w_patient = os.path.join(d_patient, f"{tag}_full.wav")
        if rec["pred_tokens"]:
            torch.manual_seed(20000 + rec["idx"]); np.random.seed(20000 + rec["idx"]); random.seed(20000 + rec["idx"])
            decode_tokens(cosy, rec["pred_tokens"], rec["tgt"], w_piper)
            torch.manual_seed(20000 + rec["idx"]); np.random.seed(20000 + rec["idx"]); random.seed(20000 + rec["idx"])
            decode_tokens(cosy, rec["pred_tokens"], _emb, w_patient)
        base = {k: v for k, v in rec.items() if k not in {"pred_tokens", "ref_tokens"}}
        base["spk_id"] = _sid; base["spk_ref"] = _emb
        rp = dict(base); rp["full_wav"] = w_piper
        rq = dict(base); rq["full_wav"] = w_patient
        print(json.dumps(rp, ensure_ascii=False), file=mp, flush=True)
        print(json.dumps(rq, ensure_ascii=False), file=mq, flush=True)
        print(f"[decode {i+1}/{len(records)}] {tag}", flush=True)
    mp.close(); mq.close()
    print(f"[done] {args.out} (piper+patient, same greedy codec)", flush=True)


if __name__ == "__main__":
    main()
