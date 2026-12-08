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

import argparse
import json
import unicodedata
from collections import defaultdict

import librosa
import numpy as np
import soundfile as sf
from jiwer import process_characters
from omnisense.models import OmniSenseVoiceSmall


def normalize(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(char for char in text if char.isalnum())


def load_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    return np.asarray(audio, dtype=np.float32)


def edit_stats(ref, hyp):
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return len(hyp), 0
    result = process_characters(ref, hyp)
    return result.substitutions + result.deletions + result.insertions, len(ref)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device-id", type=int, default=0)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    rows = [_cpdsr_json_loads(line) for line in open(args.metadata, encoding="utf-8") if line.strip()]
    model = OmniSenseVoiceSmall("iic/SenseVoiceSmall", quantize=False, device_id=args.device_id)
    utterances, totals = [], defaultdict(lambda: [0, 0, 0])
    missing = 0
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        valid = [(index, row) for index, row in enumerate(batch) if row.get("wav")]
        wavs = [load_audio(row["wav"]) for _, row in valid]
        results = model.transcribe_single_batch(wavs, language="zh", textnorm="woitn") if wavs else []
        hypotheses = {index: result.text for (index, _), result in zip(valid, results)}
        for index, row in enumerate(batch):
            if index not in hypotheses:
                missing += 1
                continue
            errors, chars = edit_stats(row.get("ref", ""), hypotheses[index])
            speaker = str(row.get("speaker", "unknown"))
            totals[speaker][0] += errors; totals[speaker][1] += chars; totals[speaker][2] += 1
            utterances.append({"speaker": speaker, "ref": row.get("ref", ""),
                               "hyp": hypotheses[index], "errors": errors, "chars": chars})

    per_speaker = {speaker: {"cer": errors / chars if chars else 0.0,
                             "errors": errors, "chars": chars, "n": count}
                   for speaker, (errors, chars, count) in sorted(totals.items())}
    all_errors = sum(value[0] for value in totals.values())
    all_chars = sum(value[1] for value in totals.values())
    summary = {
        "micro_cer": all_errors / all_chars if all_chars else 0.0,
        "macro_cer": sum(item["cer"] for item in per_speaker.values()) / len(per_speaker),
        "n": len(utterances), "missing": missing, "per_speaker": per_speaker,
    }
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump({"summary": summary, "utterances": utterances}, stream,
                  ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
