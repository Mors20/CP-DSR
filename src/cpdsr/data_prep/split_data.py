"""Build a CLEAN held-out train/val split for the dysarthric-restoration data.

POLICY (fixes the transcript-leakage that the earlier random-2% val had):
  - TORGO + UASpeech: TRANSCRIPT/WORD-disjoint -> a val sentence/word NEVER appears in train
    (for ANY speaker), so the model cannot have memorized the text. Every speaker (all
    severities) still appears in val (they each spoke some of the held-out sentences).
  - LibriTTS: recording-disjoint (libri transcripts are unique, so recording == transcript level).
  - The oversampled duplicates of any val recording are removed from train.

Val therefore covers LibriTTS + TORGO mild/moderate/severe, all UNSEEN by training.

OUTPUT (in piper_tgt/):
  - pairs_train.jsonl  <- USE THIS as the training manifest for all future experiments
  - pairs_val.jsonl    <- USE THIS as the held-out val manifest
  - split_info.json    <- the policy + seed + held-out transcript/word/recording keys (reproducible)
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

import json, re, collections, random

ROOT = _cpdsr_path('maskgct_whisper_s2a')
SRC_MANIFEST = ROOT + "/piper_tgt/pairs_full_os.jsonl"
SEED = 42
TORGO_VAL_FRAC = 0.12
UA_VAL_FRAC = 0.12
LIBRI_VAL_FRAC = 0.015

# TORGO 3-way severity (standard intelligibility binning)
SEV = {'M01': 'severe', 'M02': 'severe', 'M04': 'severe', 'F01': 'severe',
       'M03': 'moderate', 'M05': 'moderate', 'F03': 'mild', 'F04': 'mild'}


def cat(s):
    if '/TORGO/' in s:
        return 'TORGO', re.search(r'/TORGO/([^/]+)/', s).group(1)
    if 'UASpeech' in s:
        b = s.split('/')[-1]; m = re.match(r'([MF]\d+)', b); return 'UASpeech', (m.group(1) if m else b[:4])
    if 'LibriTTS' in s:
        return 'LibriTTS', s.split('/')[-3]
    return 'OTHER', '?'


def torgo_sev(spk):
    return 'control' if re.match(r'[MF]C', spk) else SEV.get(spk, '?')


def norm(t):
    return ' '.join(str(t).upper().split())


rows = [_cpdsr_json_loads(l) for l in open(SRC_MANIFEST)]
seen = set(); uniq = []
for r in rows:
    if r['src'] not in seen:
        seen.add(r['src']); uniq.append(r)

rng = random.Random(SEED)
torgo = [r for r in uniq if cat(r['src'])[0] == 'TORGO']
ua = [r for r in uniq if cat(r['src'])[0] == 'UASpeech']
libri = [r for r in uniq if cat(r['src'])[0] == 'LibriTTS']

torgo_txts = sorted(set(norm(r['text']) for r in torgo if norm(r['text'])))
rng.shuffle(torgo_txts); torgo_val_txt = set(torgo_txts[:int(len(torgo_txts) * TORGO_VAL_FRAC)])

ua_txts = sorted(set(norm(r['text']) for r in ua if norm(r['text'])))
rng.shuffle(ua_txts); ua_val_txt = set(ua_txts[:int(len(ua_txts) * UA_VAL_FRAC)])

libri_srcs = sorted(r['src'] for r in libri)
rng.shuffle(libri_srcs); libri_val_src = set(libri_srcs[:int(len(libri_srcs) * LIBRI_VAL_FRAC)])

val_srcs = set(libri_val_src)
for r in torgo:
    if norm(r['text']) in torgo_val_txt:
        val_srcs.add(r['src'])
for r in ua:
    if norm(r['text']) in ua_val_txt:
        val_srcs.add(r['src'])

val_pairs = [r for r in uniq if r['src'] in val_srcs]                 # once each
train_pairs = [r for r in rows if r['src'] not in val_srcs]           # keeps train oversampling

with open(ROOT + "/piper_tgt/pairs_train.jsonl", "w") as f:
    for r in train_pairs:
        f.write(json.dumps(r) + "\n")
with open(ROOT + "/piper_tgt/pairs_val.jsonl", "w") as f:
    for r in val_pairs:
        f.write(json.dumps(r) + "\n")

comp = collections.Counter()
for r in val_pairs:
    k, spk = cat(r['src'])
    comp[k if k != 'TORGO' else f'TORGO-{torgo_sev(spk)}'] += 1

# leakage self-checks (both MUST be 0)
train_srcs = set(r['src'] for r in train_pairs)
leak_src = len(val_srcs & train_srcs)
train_torgo_txt = set(norm(r['text']) for r in train_pairs if cat(r['src'])[0] == 'TORGO')
leak_txt = len(torgo_val_txt & train_torgo_txt)

info = {
    "seed": SEED, "source_manifest": "pairs_full_os.jsonl",
    "policy": "TORGO+UASpeech transcript/word-disjoint (val text never in train, any speaker); "
              "LibriTTS recording-disjoint; oversampled dup of val removed from train",
    "fracs": {"torgo_transcripts": TORGO_VAL_FRAC, "uaspeech_words": UA_VAL_FRAC, "libri_recordings": LIBRI_VAL_FRAC},
    "severity_map": SEV,
    "counts": {"train_lines": len(train_pairs), "val_pairs": len(val_pairs), "val_composition": dict(comp)},
    "leak_checks": {"val_src_in_train": leak_src, "torgo_val_transcript_in_train": leak_txt},
    "torgo_val_transcripts": sorted(torgo_val_txt),
    "uaspeech_val_words": sorted(ua_val_txt),
    "libri_val_srcs": sorted(libri_val_src),
}
json.dump(info, open(ROOT + "/piper_tgt/split_info.json", "w"), indent=1)

print("train lines:", len(train_pairs), "| val pairs:", len(val_pairs))
print("val composition:", dict(comp))
print("LEAK checks (both must be 0): val_src_in_train =", leak_src, "| torgo_val_txt_in_train =", leak_txt)
print("written: piper_tgt/{pairs_train.jsonl, pairs_val.jsonl, split_info.json}")
