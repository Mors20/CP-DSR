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
import os
from pathlib import Path

import torch
import torchaudio
from hyperpyyaml import load_hyperpyyaml


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--collapse", action="store_true")
    p.add_argument("--device", default="cuda")
    return _cpdsr_argument_resolver(p.parse_args(), anchor=__file__)


def load_wav(path, device):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav.to(device)


def collapse(ids):
    result = []
    for token in ids:
        if not result or token != result[-1]:
            result.append(token)
    return result


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = load_hyperpyyaml(f)
    quantizer = cfg["quantizer"].to(args.device).eval()
    state = _cpdsr_checkpoint_load(args.checkpoint, map_location="cpu")
    state.pop("epoch", None)
    state.pop("step", None)
    quantizer.load_state_dict(state, strict=True)
    for param in quantizer.parameters():
        param.requires_grad = False

    records = []
    with open(args.manifest, encoding="utf-8") as f:
        for index, line in enumerate(f):
            if index % args.num_shards == args.shard_id:
                records.append((index, _cpdsr_json_loads(line)))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    if output.exists():
        with output.open(encoding="utf-8") as f:
            done = sum(1 for _ in f)

    with output.open("a", encoding="utf-8") as out, torch.inference_mode():
        def encode_and_write(chunk):
            waveforms = []
            for _, record in chunk:
                waveforms.extend((load_wav(record["src"], args.device), load_wav(record["tgt"], args.device)))
            lengths = torch.tensor([wav.numel() for wav in waveforms], device=args.device)
            padded = torch.nn.utils.rnn.pad_sequence(waveforms, batch_first=True)
            _, ids, ids_len = quantizer.quantize(padded, lengths)
            for row, (global_index, record) in enumerate(chunk):
                src_row, tgt_row = row * 2, row * 2 + 1
                src_ids = ids[src_row, : ids_len[src_row]].cpu().tolist()
                tgt_ids = ids[tgt_row, : ids_len[tgt_row]].cpu().tolist()
                if args.collapse:
                    src_ids = collapse(src_ids)
                    tgt_ids = collapse(tgt_ids)
                result = {
                    "index": global_index, "src": record["src"],
                    "text_norm": record.get("text_norm", ""),
                    "src_token": src_ids,
                    "tgt_token": tgt_ids,
                    "is_torgo": "TORGO" in record["src"],
                }
                out.write(json.dumps(result, ensure_ascii=True) + "\n")

        for start in range(done, len(records), args.batch_size):
            chunk = records[start : start + args.batch_size]
            try:
                encode_and_write(chunk)
                out.flush()
            except Exception as exc:
                print(f"shard={args.shard_id} batch_retry start={start} error={exc!r}", flush=True)
                torch.cuda.empty_cache()
                for item in chunk:
                    try:
                        encode_and_write([item])
                    except Exception as item_exc:
                        global_index, _ = item
                        out.write(json.dumps({"index": global_index, "src": record["src"], "error": repr(item_exc)}) + "\n")
                        torch.cuda.empty_cache()
                out.flush()
            completed = min(start + len(chunk), len(records))
            if completed % 100 < args.batch_size:
                print(f"shard={args.shard_id} cached={completed}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
