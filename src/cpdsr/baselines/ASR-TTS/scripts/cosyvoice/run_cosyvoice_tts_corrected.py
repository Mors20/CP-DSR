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
import re
import sys
import traceback

import numpy as np
import soundfile as sf
import torch


WS = re.compile(r"\s+")


def clean_text(text, add_period):
    text = WS.sub(" ", str(text or "").strip())
    if add_period and text and text[-1] not in ".!?":
        text += "."
    return text


def write_silence(path, sample_rate=22050):
    sf.write(path, np.zeros(round(sample_rate * 0.25), dtype=np.float32), sample_rate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prompt_wav", required=True)
    ap.add_argument("--prompt_text", required=True)
    ap.add_argument(
        "--cosy_root",
        default=_cpdsr_path('CosyVoice'),
    )
    ap.add_argument(
        "--cosy_model",
        default=_cpdsr_path('maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B'),
    )
    ap.add_argument("--text_frontend", choices=("true", "false"), default="true")
    ap.add_argument("--mode", choices=("zero_shot", "cross_lingual"), default="zero_shot")
    ap.add_argument("--add_period", action="store_true")
    ap.add_argument("--seed", type=int, default=20260801)
    ap.add_argument("--expected_rows", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--seed_strategy", choices=("process", "per_item"), default="process"
    )
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    sys.path.insert(0, args.cosy_root)
    from cosyvoice.cli.cosyvoice import CosyVoice2

    os.makedirs(args.out_dir, exist_ok=True)
    rows = [
        _cpdsr_json_loads(line)
        for line in open(args.asr_jsonl, encoding="utf-8")
        if line.strip()
    ]
    if args.expected_rows and len(rows) != args.expected_rows:
        raise RuntimeError(f"Expected {args.expected_rows} rows, got {len(rows)}")
    frontend = args.text_frontend == "true"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32))
    cosy = CosyVoice2(args.cosy_model, fp16=torch.cuda.is_available())
    metadata_path = os.path.join(args.out_dir, "metadata_step_asrtts.jsonl")
    with open(metadata_path, "w", encoding="utf-8") as metadata:
        for index, row in enumerate(rows):
            tag = row["tag"]
            output_path = os.path.join(args.out_dir, tag + "_full.wav")
            text = clean_text(row.get("asr_text"), args.add_period)
            if args.seed_strategy == "per_item":
                torch.manual_seed(args.seed + index)
                np.random.seed((args.seed + index) % (2**32))
            error = ""
            try:
                if args.resume and os.path.isfile(output_path) and os.path.getsize(output_path) > 44:
                    pass
                elif not text:
                    write_silence(output_path)
                else:
                    if args.mode == "cross_lingual":
                        iterator = cosy.inference_cross_lingual(
                            text,
                            args.prompt_wav,
                            stream=False,
                            speed=1.0,
                            text_frontend=frontend,
                        )
                    else:
                        iterator = cosy.inference_zero_shot(
                            text,
                            args.prompt_text,
                            args.prompt_wav,
                            stream=False,
                            speed=1.0,
                            text_frontend=frontend,
                        )
                    chunks = list(iterator)
                    if not chunks:
                        write_silence(output_path, cosy.sample_rate)
                    else:
                        waveform = torch.cat(
                            [chunk["tts_speech"].detach().cpu().float().reshape(-1) for chunk in chunks]
                        ).numpy()
                        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
                        if peak > 0.98:
                            waveform = waveform / peak * 0.98
                        sf.write(output_path, waveform, cosy.sample_rate)
            except Exception:
                error = traceback.format_exc()
                write_silence(output_path)
            metadata.write(
                json.dumps(
                    {
                        "tag": tag,
                        "src": row.get("src"),
                        "ref": row.get("ref"),
                        "asr_text": row.get("asr_text", ""),
                        "tts_text": text,
                        "group": row.get("group", "all"),
                        "prompt_wav": args.prompt_wav,
                        "prompt_text": args.prompt_text,
                        "text_frontend": frontend,
                        "inference_mode": args.mode,
                        "seed": args.seed,
                        "seed_strategy": args.seed_strategy,
                        "tts_error": error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            metadata.flush()
            if (index + 1) % 10 == 0:
                print(f"generated={index + 1}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
