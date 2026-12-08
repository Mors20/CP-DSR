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
import random
import re

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
import whisper
from peft import LoraConfig, inject_adapter_in_model


PUNCT = re.compile(r"[^a-z0-9' ]+")
WS = re.compile(r"\s+")


def norm(text):
    text = str(text or "").lower().replace("-", " ")
    return WS.sub(" ", PUNCT.sub(" ", text)).strip()


def load_audio(path, sample_rate=16000):
    audio, got_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio).mean(dim=1)
    if got_rate != sample_rate:
        waveform = AF.resample(waveform, got_rate, sample_rate)
    return waveform.numpy()


def load_adapter(model, adapter_dir):
    config_json = _cpdsr_json_load(
        open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8")
    )
    config = LoraConfig(
        r=int(config_json["r"]),
        lora_alpha=int(config_json["lora_alpha"]),
        target_modules=list(config_json["target_modules"]),
        lora_dropout=float(config_json["lora_dropout"]),
        bias="none",
    )
    model = inject_adapter_in_model(config, model, adapter_name="default")
    payload = _cpdsr_checkpoint_load(os.path.join(adapter_dir, "adapter.pt"), map_location="cpu")
    missing, unexpected = model.load_state_dict(payload["adapter_state"], strict=False)
    print(
        f"loaded_adapter_update={payload.get('update', payload.get('step'))} "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--model", default="medium")
    ap.add_argument(
        "--download_root",
        default=_cpdsr_path('hf_cache/xdg/whisper'),
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expected_rows", type=int, default=361)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    model = whisper.load_model(
        args.model, download_root=args.download_root, device=args.device
    )
    if args.adapter:
        model = load_adapter(model, args.adapter)
    model.eval()

    rows = []
    for index, line in enumerate(open(args.manifest, encoding="utf-8")):
        row = _cpdsr_json_loads(line)
        row["tag"] = row.get("tag") or (
            f"{index:04d}_{str(row.get('group', 'all')).replace('-', '_')}"
        )
        # Raw TORGO/LibriTTS transcripts are authoritative. Some generated
        # text_norm entries incorrectly merge punctuation-separated words.
        row["ref"] = norm(row.get("text") or row.get("text_norm"))
        rows.append(row)
    if args.expected_rows and len(rows) != args.expected_rows:
        raise RuntimeError(
            f"Expected {args.expected_rows} held-out rows, got {len(rows)}"
        )

    done = set()
    if os.path.exists(args.out_jsonl):
        for line in open(args.out_jsonl, encoding="utf-8"):
            try:
                done.add(_cpdsr_json_loads(line)["tag"])
            except (json.JSONDecodeError, KeyError):
                pass
    with open(args.out_jsonl, "a" if done else "w", encoding="utf-8") as output:
        for index, row in enumerate(rows, 1):
            if row["tag"] in done:
                continue
            error = ""
            try:
                result = model.transcribe(
                    load_audio(row["src"]),
                    language="en",
                    fp16=args.device.startswith("cuda"),
                    verbose=False,
                )
                hypothesis = norm(result["text"])
            except Exception as exc:
                hypothesis = ""
                error = repr(exc)
            output.write(
                json.dumps(
                    {
                        "tag": row["tag"],
                        "src": row["src"],
                        "ref": row["ref"],
                        "asr_text": hypothesis,
                        "group": row.get("group", "all"),
                        "error": error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            output.flush()
            if index % 10 == 0:
                print(f"transcribed={index}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
