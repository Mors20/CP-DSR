"""Score reconstructed UASpeech words using greedy Jasper decoding."""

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

import argparse, os, re, sys, json, tempfile
import nemo.collections.asr as na
import librosa, soundfile as sf
from collections import defaultdict
NEMO = _cpdsr_path('models/stt_en_jasper10x5dr.nemo')
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory")
parser.add_argument("label", nargs="?")
parser.add_argument("--metadata", type=_CPDSRPath)
args = parser.parse_args()
d, label = args.directory, args.label or args.directory
TMP = tempfile.mkdtemp()
KEEP = re.compile(r"[^a-z' ]+"); WS = re.compile(r"\s+")
norm = lambda t: WS.sub(" ", KEEP.sub(" ", str(t or "").lower())).strip()
def trim(wp):
    y, _ = librosa.load(wp, sr=16000); yt, _ = librosa.effects.trim(y, top_db=30)
    if len(yt) < 400: yt = y
    o = os.path.join(TMP, os.path.basename(wp)); sf.write(o, yt, 16000); return o
def lev(a, b):
    m, n = len(a), len(b); dp = list(range(n + 1))
    for i in range(1, m + 1):
        p = dp[0]; dp[0] = i
        for j in range(1, n + 1):
            c = dp[j]; dp[j] = min(dp[j] + 1, dp[j - 1] + 1, p + (a[i - 1] != b[j - 1])); p = c
    return dp[n]
def spk(tag):
    m = re.search(r"([FM]C?\d+)", str(tag)); return m.group(1) if m else "?"
rows = [_cpdsr_json_loads(l) for l in open(args.metadata or os.path.join(d, "asr_compare.jsonl"))]
model = na.models.EncDecCTCModel.restore_from(NEMO, map_location="cpu"); model.eval()
items = []
for r in rows:
    w = os.path.join(d, r["tag"] + "_full.wav")
    if not os.path.isfile(w): raise FileNotFoundError(w)
    items.append((spk(r["tag"]), w, norm(r.get("ref", ""))))
hyps = [norm(h) for h in model.transcribe(paths2audio_files=[trim(w) for _, w, _ in items], batch_size=32)]
per = defaultdict(lambda: {"r": [], "h": []})
for (s, _, ref), hyp in zip(items, hyps):
    per[s]["r"].append(ref); per[s]["h"].append(hyp)
print("===== Jasper per-word (capped) RECON WER [%s] =====" % label)
print("spk    n   seqWER  cappedWER")
R = []; H = []
for s in sorted(per):
    r = per[s]["r"]; h = per[s]["h"]
    seq_e = sum(lev(a.split(), b.split()) for a, b in zip(r, h)); seq_w = sum(max(1, len(a.split())) for a in r)
    cap = sum(min(1.0, lev(a.split(), b.split()) / max(1, len(a.split()))) for a, b in zip(r, h)) / len(r)
    print("%-5s %4d  %.3f   %.3f" % (s, len(r), seq_e / seq_w, cap))
    R += list(zip(r, h))
seq_e = sum(lev(a.split(), b.split()) for a, b in R); seq_w = sum(max(1, len(a.split())) for a, _ in R)
cap = sum(min(1.0, lev(a.split(), b.split()) / max(1, len(a.split()))) for a, b in R) / len(R)
print("ALL   %4d  seqWER=%.3f  cappedWER=%.3f" % (len(R), seq_e / seq_w, cap))
