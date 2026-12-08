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
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from piper import PiperVoice, SynthesisConfig


def write_silence(path, sample_rate=22050):
    sf.write(path, np.zeros(round(sample_rate * 0.25), dtype=np.float32), sample_rate)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--length_scale", type=float, default=1.3)
    ap.add_argument("--noise_scale", type=float, default=0.667)
    ap.add_argument("--noise_w_scale", type=float, default=0.8)
    ap.add_argument("--expected_rows", type=int, default=361)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    rows = [_cpdsr_json_loads(line) for line in open(args.asr_jsonl, encoding="utf-8") if line.strip()]
    if args.expected_rows and len(rows) != args.expected_rows:
        raise RuntimeError(f"Expected {args.expected_rows} rows, got {len(rows)}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(args.model, config_path=args.model + ".json", use_cuda=False)
    synthesis = SynthesisConfig(
        length_scale=args.length_scale,
        noise_scale=args.noise_scale,
        noise_w_scale=args.noise_w_scale,
    )
    metadata_path = out_dir / "metadata_step_asrtts.jsonl"
    with metadata_path.open("w", encoding="utf-8") as metadata:
        for index, row in enumerate(rows, 1):
            output_path = out_dir / f"{row['tag']}_full.wav"
            text = " ".join(str(row.get("asr_text") or "").split())
            error = ""
            try:
                if text:
                    with wave.open(str(output_path), "wb") as wav_file:
                        voice.synthesize_wav(text, wav_file, syn_config=synthesis)
                else:
                    write_silence(output_path)
            except Exception as exc:
                error = repr(exc)
                write_silence(output_path)
            metadata.write(
                json.dumps(
                    {
                        "tag": row["tag"],
                        "src": row.get("src"),
                        "ref": row.get("ref"),
                        "asr_text": row.get("asr_text", ""),
                        "tts_text": text,
                        "group": row.get("group", "all"),
                        "piper_model": os.path.basename(args.model),
                        "length_scale": args.length_scale,
                        "noise_scale": args.noise_scale,
                        "noise_w_scale": args.noise_w_scale,
                        "tts_error": error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            metadata.flush()
            if index % 25 == 0:
                print(f"generated={index}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
