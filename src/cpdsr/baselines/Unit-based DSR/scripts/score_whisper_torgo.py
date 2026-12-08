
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

import argparse
import glob
import json
import os
import re
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import jiwer
import torch
import torchaudio.functional as AF
import soundfile as sf
import whisper


PUNCT = re.compile(r"[^a-z0-9' ]+")
WS = re.compile(r"\s+")


def norm(s):
    s = str(s or "").lower().replace("-", " ")
    s = PUNCT.sub(" ", s)
    return WS.sub(" ", s).strip()


def load_audio_no_ffmpeg(path, sr=16000):
    audio, got_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(audio).mean(dim=1)
    if got_sr != sr:
        wav = AF.resample(wav, got_sr, sr)
    return wav.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recon_dir")
    ap.add_argument("--whisper_model", default="medium")
    ap.add_argument("--download_root", default=_cpdsr_path('hf_cache/xdg/whisper'))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_json", default="")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    meta = sorted(glob.glob(os.path.join(args.recon_dir, "metadata_step*.jsonl")))
    assert meta, "no metadata_step*.jsonl in %s" % args.recon_dir
    rows = [_cpdsr_json_loads(l) for l in open(meta[-1], encoding="utf-8")]
    wm = whisper.load_model(args.whisper_model, download_root=args.download_root, device=args.device)
    buckets = defaultdict(lambda: [[], []])
    refs, hyps = [], []
    details = []
    missing = 0
    for r in rows:
        wav = os.path.join(args.recon_dir, r["tag"] + "_full.wav")
        if not os.path.exists(wav):
            missing += 1
            continue
        audio = load_audio_no_ffmpeg(wav)
        hyp = norm(wm.transcribe(audio, language="en", fp16=args.device.startswith("cuda"), verbose=False)["text"]) or "<e>"
        ref = norm(r.get("ref") or "") or "<e>"
        group = str(r.get("group", "all"))
        buckets[group][0].append(ref)
        buckets[group][1].append(hyp)
        refs.append(ref)
        hyps.append(hyp)
        details.append({"tag": r["tag"], "group": group, "ref": ref, "hyp": hyp, "asr_text": r.get("asr_text", "")})
    result = {}
    for group in sorted(buckets):
        R, H = buckets[group]
        wer = jiwer.wer(R, H)
        result[group] = {"n": len(R), "wer": wer}
        print("%-18s %4d WER=%.4f" % (group, len(R), wer))
    all_wer = jiwer.wer(refs, hyps)
    result["ALL"] = {"n": len(refs), "wer": all_wer, "missing": missing}
    print("ALL %d WER=%.4f missing=%d" % (len(refs), all_wer, missing))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump({"summary": result, "details": details}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
