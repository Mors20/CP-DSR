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
from pathlib import Path

import jiwer
import torch
import torchaudio
from transformers import AutoModelForCTC, AutoProcessor


def load_audio(path):
    waveform, sample_rate = torchaudio.load(path)
    waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    return waveform.squeeze(0).numpy()


def tokens(value):
    return [token for token in value.strip().split() if token and token != "|"]


def main():
    parser = argparse.ArgumentParser(description="Corpus PER using Meta's eSpeak phoneme CTC model.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCTC.from_pretrained(args.model, local_files_only=True).to(args.device).eval()
    rows = [_cpdsr_json_loads(line) for line in open(args.metadata, encoding="utf-8") if line.strip()]
    if len(rows) != 361:
        raise RuntimeError(f"Expected 361 rows, got {len(rows)}")

    totals = {"substitutions": 0, "deletions": 0, "insertions": 0, "reference_phonemes": 0}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream, torch.inference_mode():
        for position, row in enumerate(rows, 1):
            audio = load_audio(row["wav"])
            values = processor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(args.device)
            prediction = processor.batch_decode(model(values).logits.argmax(dim=-1))[0]
            reference = processor.tokenizer.phonemize(row["text"].lower())
            ref_tokens, hyp_tokens = tokens(reference), tokens(prediction)
            stats = jiwer.process_words(" ".join(ref_tokens), " ".join(hyp_tokens))
            count = len(ref_tokens)
            result = {
                "index": row["index"], "tag": row["tag"],
                "reference_ipa": " ".join(ref_tokens), "hypothesis_ipa": " ".join(hyp_tokens),
                "substitutions": stats.substitutions, "deletions": stats.deletions,
                "insertions": stats.insertions, "reference_phonemes": count,
                "per": (stats.substitutions + stats.deletions + stats.insertions) / max(count, 1),
            }
            for key in ("substitutions", "deletions", "insertions"):
                totals[key] += result[key]
            totals["reference_phonemes"] += count
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if position % 10 == 0:
                stream.flush()
                print(f"processed={position}/361", flush=True)

    totals["count"] = 361
    totals["per"] = (
        totals["substitutions"] + totals["deletions"] + totals["insertions"]
    ) / totals["reference_phonemes"]
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
