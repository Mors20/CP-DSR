"""Whisper-medium RECON WER scorer for a recon dir produced by inference/infer_full.py.

Reads the newest metadata_step*.jsonl in the dir, transcribes {tag}_full.wav with whisper-medium
(the historical TORGO protocol: language=en, fp16, download_root=hf_cache/xdg/whisper), and reports
jiwer WER vs the reference with the historical normalization (lowercase, hyphen->space,
keep [a-z0-9' ]). Prints per-group rows and a parseable "ALL <n> WER=<x>" line.

usage: whisper_wer_torgo.py <recon_dir> [--field full_wav]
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

import argparse, glob, json, os, re
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import jiwer
import whisper

WHISPER_ROOT = os.environ.get("WHISPER_ROOT", _cpdsr_path('hf_cache/xdg/whisper'))
_PUNCT = re.compile(r"[^a-z0-9' ]+")
_WS = re.compile(r"\s+")


def norm(s):
    s = str(s).lower().replace("-", " ")
    s = _PUNCT.sub(" ", s)
    return _WS.sub(" ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recon_dir")
    ap.add_argument("--references", required=True)
    ap.add_argument("--metadata")
    ap.add_argument("--whisper_model", default="medium")
    a = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    directory = _CPDSRPath(a.recon_dir)
    choices = sorted(directory.glob("metadata_step*.jsonl"))
    if (directory/"metadata.jsonl").is_file(): choices.append(directory/"metadata.jsonl")
    if not a.metadata and len(choices)!=1: ap.error("Supply --metadata to identify one reconstruction manifest")
    with open(a.metadata or choices[0],encoding="utf-8") as f:
        rows = [_cpdsr_json_loads(line) for line in f if line.strip()]
    from check_reconstruction import check_reconstruction
    with open(a.references,encoding="utf-8") as f:
        check_reconstruction(rows, (_cpdsr_json_loads(line) for line in f if line.strip()), directory)
    if any(not norm(r["ref"]) for r in rows): raise ValueError("Empty normalized reference")
    wm = whisper.load_model(a.whisper_model, download_root=WHISPER_ROOT, device="cuda")
    buckets = {}
    refs, hyps = [], []
    per_utt = []
    n_missing = 0
    for r in rows:
        wav = os.path.join(a.recon_dir, r["tag"] + "_full.wav")
        hyp = norm(wm.transcribe(wav, language="en", fp16=True, verbose=False)["text"]) or "<e>"
        ref = norm(r.get("ref") or "") or "<e>"
        g = str(r.get("group", "all"))
        buckets.setdefault(g, [[], []])
        buckets[g][0].append(ref); buckets[g][1].append(hyp)
        refs.append(ref); hyps.append(hyp)
        per_utt.append((r["tag"], g, ref, hyp))
    for g in sorted(buckets):
        R, H = buckets[g]
        print("%-18s %4d WER=%.4f" % (g, len(R), jiwer.wer(R, H)))
    print("ALL %d WER=%.4f missing=%d" % (len(refs), jiwer.wer(refs, hyps), n_missing))
    TAB = chr(9); NL = chr(10)
    with open(os.path.join(a.recon_dir, "hyps.tsv"), "w", encoding="utf-8") as fo:
        for tag, g, ref, hyp in per_utt:
            fo.write(TAB.join((tag, g, ref, hyp)) + NL)


if __name__ == "__main__":
    main()
