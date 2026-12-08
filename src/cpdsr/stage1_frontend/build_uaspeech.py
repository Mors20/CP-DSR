"""Build UASpeech dysarthric-isolated-word pairs (src = patient word wav, text = word, tgt = Piper word),
reusing synth_piper's Piper synth. Labels from HTK mlf (filename->WORD); match by (spk_block_wordcode)
with the mic suffix stripped (robust regardless of which mic the mlf lists). Dysarthric speakers only
(M*/F*, NOT control CM*/CF*). Writes piper_tgt/uaspeech_pairs.jsonl."""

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

import os, sys, json, glob, re
sys.path.insert(0, _cpdsr_path('maskgct_whisper_s2a'))
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from collections import Counter
import synth_piper as SP

EXT = _cpdsr_path('UASpeech/ext/UASpeech')
MLF_DIR = EXT + "/mlf"
AUDIO_DIR = EXT + "/audio/noisereduce"
OUT_MANIFEST = SP.OUT + "/uaspeech_pairs.jsonl"


def strip_mic(uid):
    return re.sub(r"_M\d+$", "", uid)   # M04_B3_UW6_M8 -> M04_B3_UW6


def parse_mlf(path):
    d, cur = {}, None
    for ln in open(path):
        ln = ln.strip()
        if ln.startswith('"'):
            m = re.search(r"/([^/]+)\.lab", ln)
            cur = m.group(1) if m else None
        elif ln == ".":
            cur = None
        elif cur and ln and ln != "#!MLF!#":
            d[strip_mic(cur)] = ln          # (spk_block_wordcode) -> WORD
            cur = None
    return d


def main():
    id2word = {}
    for mlf in glob.glob(MLF_DIR + "/*/*_word.mlf"):
        spk = os.path.basename(os.path.dirname(mlf))
        if spk.startswith("C"):             # control CM*/CF*
            continue
        id2word.update(parse_mlf(mlf))
    print(f"[mlf] dysarthric label entries = {len(id2word)}", flush=True)

    pairs, miss, nonword = [], 0, 0
    for wav in glob.glob(AUDIO_DIR + "/*/*_M3.wav"):
        spk = os.path.basename(os.path.dirname(wav))
        if spk.startswith("C"):
            continue
        base = strip_mic(os.path.basename(wav)[:-4])
        word = id2word.get(base)
        if not word:
            miss += 1; continue
        w = word.strip().upper()
        if not re.fullmatch(r"[A-Z][A-Z'\-]*", w):
            nonword += 1; continue
        if os.path.getsize(wav) < 1200:
            continue
        pairs.append((wav, w))
    print(f"[pairs] uaspeech dysarthric M3 pairs = {len(pairs)}  (label-miss {miss}, non-word {nonword})", flush=True)
    spkc = Counter(os.path.basename(os.path.dirname(w)) for w, _ in pairs)
    print(f"[speakers] {dict(sorted(spkc.items()))}", flush=True)
    uniq = {SP.hid(w): w for _, w in pairs}
    print(f"[synth] unique words = {len(uniq)} (dedup from {len(pairs)})", flush=True)

    items = list(uniq.items())
    ctx = get_context("spawn")
    done = errs = 0
    with ProcessPoolExecutor(max_workers=16, mp_context=ctx, initializer=SP.init) as ex:
        for r in as_completed([ex.submit(SP.synth, it) for it in items]):
            res = r.result(); done += 1
            if isinstance(res, str) and res.startswith("ERR"):
                errs += 1
                if errs <= 5:
                    print(res, flush=True)
            if done % 200 == 0:
                print(f"  synth {done}/{len(items)} (err {errs})", flush=True)

    with open(OUT_MANIFEST, "w") as f:
        for src, w in pairs:
            f.write(json.dumps({"src": src, "text": w, "tgt": f"{SP.OUT}/{SP.hid(w)}.wav"}) + "\n")
    print(f"[done] synth={done} err={errs} | wrote {OUT_MANIFEST} ({len(pairs)} pairs)", flush=True)


if __name__ == "__main__":
    main()
