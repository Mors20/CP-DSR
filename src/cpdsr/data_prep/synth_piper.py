"""Synthesize UNIFIED-voice Piper (en_US-lessac-medium) pseudo-targets for TORGO + LibriTTS transcripts.
Piper is deterministic -> dedup by transcript hash -> piper_tgt/<hash>.wav (synth each unique once, parallel).
Writes pairs.jsonl: {src=source wav, text=transcript, tgt=piper wav}. The training reads this (src->whisper, tgt->C0)."""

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

import os, io, csv, json, wave, hashlib, glob, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import numpy as np, scipy.io.wavfile, scipy.signal
import torch

ROOT = _cpdsr_path('maskgct_whisper_s2a')
MODEL = _cpdsr_path('WhisperSpeech_s2s/piper_voices/en_US-lessac-medium/en_US-lessac-medium.onnx')
OUT = ROOT + "/piper_tgt"
CLARIS_CSV = _cpdsr_path('claris_torgo_work_ttds/metadata/paired_metadata_f5tts_torgo.csv')
LIBRI_WAV = _cpdsr_path('LibriTTS/LibriTTS')   # scan train-clean-* subsets below
INDEX = ROOT + "/combined_index2.pt"
SR = 16000


def norm(t):
    return " ".join(str(t or "").split())


def hid(t):
    return hashlib.md5(t.upper().encode()).hexdigest()[:16]


def collect(libri_cap=None):
    pairs = []
    # TORGO: source(abnormal) wav + transcript, from claris paired metadata
    with open(CLARIS_CSV) as f:
        for row in csv.DictReader(f):
            src = row.get("abnormal_audio_abspath", ""); txt = norm(row.get("text", ""))
            if src and os.path.exists(src) and 2 <= len(txt) <= 220:
                pairs.append((src, txt))
    n_torgo = len(pairs)
    # LibriTTS: scan ALL of train-clean-100 directly (wav + .normalized.txt), capped at libri_cap
    nlib = 0
    for wav in sorted(glob.glob(LIBRI_WAV + "/train-clean-*/*/*/*.wav")):
        tf = wav.replace(".wav", ".normalized.txt")
        if not os.path.exists(tf):
            continue
        try:
            txt = norm(open(tf).read())
        except Exception:
            continue
        if 2 <= len(txt) <= 220:
            pairs.append((wav, txt)); nlib += 1
            if libri_cap and nlib >= libri_cap:
                break
    print(f"[collect] pairs={len(pairs)} (torgo={n_torgo} libri={nlib})", flush=True)
    return pairs


VOICE = SYN = None


def init():
    global VOICE, SYN
    import onnxruntime as ort
    from piper.config import SynthesisConfig
    from piper.voice import PiperVoice
    VOICE = PiperVoice.load(MODEL, use_cuda=False)
    # ~5 onnxruntime intra-op threads per worker; with ~16 workers that's ~80 threads on 96 cores (balanced).
    so = ort.SessionOptions(); so.intra_op_num_threads = 5; so.inter_op_num_threads = 1
    VOICE.session = ort.InferenceSession(MODEL, sess_options=so, providers=["CPUExecutionProvider"])
    SYN = SynthesisConfig(length_scale=1.3, noise_scale=0.667, noise_w_scale=0.8)


def synth(item):
    h, txt = item
    wp = f"{OUT}/{h}.wav"
    if os.path.exists(wp) and os.path.getsize(wp) > 100:
        return h
    try:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            VOICE.synthesize_wav(txt, wf, syn_config=SYN)
        buf.seek(0)
        sr, a = scipy.io.wavfile.read(buf)
        if a.ndim > 1:
            a = a.mean(1)
        if sr != SR:
            a = scipy.signal.resample_poly(a.astype(np.float32), SR, sr)
        a = np.clip(a, -32768, 32767).astype(np.int16)
        scipy.io.wavfile.write(wp, SR, a)
    except Exception as e:
        return f"ERR {h}: {e}"
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri", type=int, default=200000)  # >= all train-clean-100 + 360
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--manifest", default="pairs.jsonl")  # use pairs_big.jsonl to not clobber a running train
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    os.makedirs(OUT, exist_ok=True)
    pairs = collect(libri_cap=args.libri)
    uniq = {}
    for _, t in pairs:
        uniq[hid(t)] = t
    items = list(uniq.items())
    print(f"[synth] unique transcripts={len(items)} (dedup from {len(pairs)} pairs)", flush=True)
    ctx = get_context("spawn")
    done = errs = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=init) as ex:
        for r in as_completed([ex.submit(synth, it) for it in items]):
            res = r.result(); done += 1
            if isinstance(res, str) and res.startswith("ERR"):
                errs += 1
                if errs <= 5:
                    print(res, flush=True)
            if done % 1000 == 0:
                print(f"  synth {done}/{len(items)} (err {errs})", flush=True)
    mpath = OUT + "/" + args.manifest
    with open(mpath, "w") as f:
        for src, txt in pairs:
            f.write(json.dumps({"src": src, "text": txt, "tgt": f"{OUT}/{hid(txt)}.wav"}) + "\n")
    print(f"[done] synth={done} err={errs} | wrote {mpath} ({len(pairs)} pairs)", flush=True)


if __name__ == "__main__":
    main()
