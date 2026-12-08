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
import hashlib
import json
import os
import re
import random
import sys
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


SPEAKER_RE = re.compile(r"[/\\]((?:F|M|FC|MC)\d{2})[/\\]")


def speaker_for(row):
    value = row.get("speaker", "")
    if value:
        return value
    match = SPEAKER_RE.search(row.get("src", ""))
    if not match:
        raise ValueError(f"Cannot determine speaker from {row.get('src')}")
    return match.group(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--patient-refs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cosy-root", required=True)
    parser.add_argument("--cosy-model", required=True)
    parser.add_argument("--text-key", default="asr_text")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--conditioning", choices=["zero_shot", "embedding_only"], default="zero_shot")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    sys.path.insert(0, args.cosy_root)
    from cosyvoice.cli.cosyvoice import CosyVoice2

    refs = _cpdsr_json_load(open(args.patient_refs, encoding="utf-8"))
    rows = [_cpdsr_json_loads(line) for line in open(args.input, encoding="utf-8") if line.strip()]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata_path = output / f"metadata_shard{args.shard_id:02d}.jsonl"
    completed = set()
    if metadata_path.exists():
        for line in metadata_path.open(encoding="utf-8"):
            item = _cpdsr_json_loads(line)
            if item.get("conditioning", "zero_shot") != args.conditioning:
                raise ValueError("Output directory contains a different conditioning protocol")
            if not item.get("tts_error") and Path(item["wav"]).is_file():
                completed.add(item["index"])

    cosy = CosyVoice2(args.cosy_model, fp16=torch.cuda.is_available())
    with metadata_path.open("a", encoding="utf-8") as stream:
        for index, row in enumerate(rows):
            if index % args.num_shards != args.shard_id or index in completed:
                continue
            speaker = speaker_for(row)
            ref = refs[speaker]
            if args.text_key not in row:
                raise ValueError(f"Missing ASR text field: {args.text_key}")
            text = str(row[args.text_key] or "").strip()
            tag = row.get("tag") or f"{index:06d}_{hashlib.md5(row['src'].encode()).hexdigest()[:12]}"
            wav_path = output / f"{tag}_full.wav"
            torch.manual_seed(args.seed + index)
            random.seed(args.seed + index)
            np.random.seed((args.seed + index) % (2**32))
            error = ""
            try:
                if not text:
                    sf.write(wav_path, np.zeros(4000, dtype=np.float32), 16000)
                else:
                    if args.conditioning == "embedding_only":
                        chunks = []
                        for part in cosy.frontend.text_normalize(text, split=True):
                            token, length = cosy.frontend._extract_text_token(part)
                            embedding = cosy.frontend._extract_spk_embedding(ref["path"])
                            dev = embedding.device
                            chunks.extend(cosy.model.tts(text=token, text_len=length,
                                llm_embedding=embedding, flow_embedding=embedding,
                                flow_prompt_speech_token=torch.zeros(1, 0, dtype=torch.int32, device=dev),
                                prompt_speech_feat=torch.zeros(1, 0, 80, device=dev),
                                stream=False, speed=1.0))
                    else:
                        chunks = list(cosy.inference_zero_shot(
                            text, ref["text"], ref["path"], stream=False,
                            speed=1.0, text_frontend=True,
                        ))
                    waveform = torch.cat([
                        chunk["tts_speech"].detach().cpu().float().reshape(-1)
                        for chunk in chunks
                    ]).numpy()
                    sf.write(wav_path, waveform, cosy.sample_rate)
            except Exception:
                error = traceback.format_exc()
                if wav_path.exists():
                    wav_path.unlink()
            result = {
                "index": index, "tag": tag, "speaker": speaker,
                "src": row.get("src"), "ref": row.get("ref") or row.get("text_norm") or row.get("text"),
                "asr_text": row.get("asr_text", ""), "tts_text": text,
                "group": row.get("group", ""), "wav": str(wav_path),
                "prompt_wav": ref["path"], "prompt_text": ref["text"],
                "seed": args.seed + index, "tts_error": error,
                "conditioning": args.conditioning,
            }
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            if (index + 1) % 25 == 0:
                print(f"shard={args.shard_id} scanned={index + 1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
