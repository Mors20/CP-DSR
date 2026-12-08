#!/usr/bin/env python3
"""Official CosyVoice inference with per-item seeds and atomic success records."""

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
from pathlib import Path
import random
import re
import numpy as np
import soundfile as sf
import torch
from prepare import atomic_text, md5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr-jsonl", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--prompt-wav", type=Path, required=True)
    ap.add_argument("--prompt-text", required=True)
    ap.add_argument("--expected-rows", type=int, required=True)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    from cosyvoice.cli.cosyvoice import CosyVoice2

    rows = [_cpdsr_json_loads(s) for s in args.asr_jsonl.read_text().splitlines() if s.strip()]
    assert len(rows) == args.expected_rows and len({r['tag'] for r in rows}) == len(rows)
    assert not any(r.get("error") for r in rows)
    args.out.mkdir(parents=True, exist_ok=True)
    llm = (args.model / "llm.pt").resolve()
    signature = {"asr_md5": md5(args.asr_jsonl), "llm_path": str(llm), "llm_size": llm.stat().st_size,
                 "llm_mtime_ns": llm.stat().st_mtime_ns, "prompt_md5": md5(args.prompt_wav), "prompt_text": args.prompt_text,
                 "seed": 0, "seed_strategy": "per_item", "text_frontend": False, "mode": "zero_shot"}
    signature_path = args.out / "inference_config.json"
    if signature_path.exists():
        assert _cpdsr_json_loads(signature_path.read_text()) == signature, "output belongs to a different checkpoint/config"
    else:
        atomic_text(signature_path, json.dumps(signature, indent=2))
    done_dir = args.out / "item_records"
    done_dir.mkdir(exist_ok=True)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    model = None
    metadata = []
    for index, row in enumerate(rows):
        tag = row["tag"]
        assert Path(tag).name == tag
        wav = args.out / f"{tag}_full.wav"
        marker = done_dir / f"{tag}.json"
        if marker.exists():
            item = _cpdsr_json_loads(marker.read_text())
            assert wav.is_file() and md5(wav) == item["wav_md5"], "damaged completed waveform"
            metadata.append(item)
            continue
        text = re.sub(r"\s+", " ", str(row.get("asr_text") or "").strip())
        random.seed(index); np.random.seed(index); torch.manual_seed(index)
        if not text:
            rate, waveform = 24000, np.zeros(6000, dtype=np.float32)
        else:
            if model is None:
                model = CosyVoice2(str(args.model), fp16=torch.cuda.is_available())
                random.seed(index); np.random.seed(index); torch.manual_seed(index)
            chunks = list(model.inference_zero_shot(text, args.prompt_text, str(args.prompt_wav), stream=False, speed=1.0, text_frontend=False))
            if not chunks:
                raise RuntimeError(f"empty TTS output for {tag}")
            waveform = torch.cat([c["tts_speech"].detach().cpu().float().reshape(-1) for c in chunks]).numpy()
            if not waveform.size or not np.isfinite(waveform).all() or np.max(np.abs(waveform)) < 1e-6:
                raise RuntimeError(f"invalid TTS waveform for {tag}")
            peak = np.max(np.abs(waveform))
            if peak > 0.98:
                waveform = waveform / peak * 0.98
            rate = model.sample_rate
        tmp = wav.with_name(f".{wav.stem}.{os.getpid()}.tmp.wav")
        sf.write(tmp, waveform, rate)
        os.replace(tmp, wav)
        item = {**row, "tts_text": text, "tts_error": "", "seed": index, "seed_strategy": "per_item",
                "prompt_wav": str(args.prompt_wav), "prompt_text": args.prompt_text, "wav_md5": md5(wav)}
        atomic_text(marker, json.dumps(item) + "\n")
        metadata.append(item)
        print(f"generated={index + 1}/{len(rows)} tag={tag}", flush=True)
    atomic_text(args.out / "metadata_step_asrtts.jsonl", "".join(json.dumps(r) + "\n" for r in metadata))


if __name__ == "__main__":
    main()
