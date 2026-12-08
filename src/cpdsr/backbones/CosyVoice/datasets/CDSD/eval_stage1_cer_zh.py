#!/usr/bin/env python3
"""Evaluate the CDSD Mandarin CTC frontend on a fixed JSONL subset."""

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
import collections
import json
import os
import unicodedata

import numpy as np
import torch

import common as C
from train_stage1_wavlm_ctc_zh import MandarinWav2Vec2ForCTC
from transformers import Wav2Vec2FeatureExtractor


def normalize(text):
    return "".join(
        char for char in unicodedata.normalize("NFKC", str(text)).lower()
        if char.isalnum()
    )


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for row_index, ref_char in enumerate(reference, 1):
        current = [row_index]
        for column_index, hyp_char in enumerate(hypothesis, 1):
            current.append(min(
                current[-1] + 1,
                previous[column_index] + 1,
                previous[column_index - 1] + (ref_char != hyp_char),
            ))
        previous = current
    return previous[-1]


def decode(ids, id_to_char, blank):
    output = []
    previous = None
    for token in ids:
        token = int(token)
        if token != previous and token != blank:
            char = id_to_char.get(token, "")
            if char not in {"[UNK]", "[PAD]"}:
                output.append(" " if char == "|" else char)
        previous = token
    return "".join(output).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    rows = [_cpdsr_json_loads(line) for line in open(args.manifest, encoding="utf-8")]
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(args.checkpoint, local_files_only=True)
    model = MandarinWav2Vec2ForCTC.from_pretrained(args.checkpoint, local_files_only=True).cuda().eval()
    with open(os.path.join(args.checkpoint, "vocab.json"), encoding="utf-8") as handle:
        id_to_char = {int(value): key for key, value in _cpdsr_json_load(handle).items()}
    blank = int(model.config.pad_token_id)
    totals = collections.defaultdict(lambda: [0, 0, 0])
    hypotheses = []

    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        audio = [C.load_resample(row["src"], 16000).astype(np.float32) for row in batch]
        inputs = extractor(
            audio, sampling_rate=16000, padding=True, return_attention_mask=True,
            return_tensors="pt",
        )
        input_values = inputs.input_values.cuda()
        attention_mask = inputs.attention_mask.cuda()
        with torch.no_grad():
            logits = model(input_values, attention_mask=attention_mask).logits
        lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)).long().tolist()
        predictions = logits.argmax(-1).cpu()
        for row, prediction, length in zip(batch, predictions, lengths):
            hypothesis = decode(prediction[:length].tolist(), id_to_char, blank)
            reference_norm = normalize(row.get("text_norm") or row.get("text"))
            hypothesis_norm = normalize(hypothesis)
            edits = edit_distance(reference_norm, hypothesis_norm)
            speaker = str(row["speaker"])
            for key in (speaker, "ALL"):
                totals[key][0] += edits
                totals[key][1] += len(reference_norm)
                totals[key][2] += 1
            hypotheses.append({
                **row, "hypothesis": hypothesis, "edits": edits,
                "reference_chars": len(reference_norm),
            })
        print(f"evaluated {min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)

    result = {
        key: {"cer": edits / max(chars, 1), "edits": edits, "chars": chars, "n": count}
        for key, (edits, chars, count) in sorted(totals.items())
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    with open(args.out + ".hypotheses.jsonl", "w", encoding="utf-8") as handle:
        for row in hypotheses:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
