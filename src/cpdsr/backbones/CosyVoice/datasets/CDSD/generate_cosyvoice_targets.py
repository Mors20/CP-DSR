#!/usr/bin/env python3
"""Generate fixed-speaker Mandarin CosyVoice2 targets for CDSD manifests."""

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
from pathlib import Path

import numpy as np
import torch
import torchaudio


PROMPT_TEXT = "希望你以后能够做的比我还好呦。"


def valid_wav(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        info = torchaudio.info(str(path))
        return info.num_frames > 1000 and info.sample_rate > 0
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cosy_root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt_wav", type=Path, required=True)
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    parser.add_argument("--status", type=Path, required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    import sys
    sys.path.insert(0, str(args.cosy_root))
    sys.path.insert(0, str(args.cosy_root / "third_party" / "Matcha-TTS"))
    from cosyvoice.cli.cosyvoice import AutoModel

    rows = {}
    for manifest in args.manifests:
        with open(manifest, encoding="utf-8") as handle:
            for line in handle:
                row = _cpdsr_json_loads(line)
                rows[f'{row["speaker"]}:{row["utt_id"]}'] = row
    ordered = [rows[key] for key in sorted(rows)]
    assigned = [row for index, row in enumerate(ordered) if index % args.num_shards == args.shard]
    args.status.parent.mkdir(parents=True, exist_ok=True)

    model = AutoModel(model_dir=str(args.model))
    speaker_id = f"cdsd_fixed_zh_{args.shard}"
    ok = model.add_zero_shot_spk(PROMPT_TEXT, str(args.prompt_wav), speaker_id)
    if not ok:
        raise RuntimeError("CosyVoice rejected the fixed zero-shot speaker prompt")

    generated = skipped = failed = 0
    with args.status.open("a", encoding="utf-8", buffering=1) as status:
        for row in assigned:
            target = Path(row["tgt"])
            if valid_wav(target):
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".tmp.wav")
            seed = int.from_bytes(row["utt_id"].encode("utf-8"), "little") % (2**31)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            try:
                chunks = list(model.inference_zero_shot(
                    row["text_norm"], "", "", zero_shot_spk_id=speaker_id
                ))
                if not chunks:
                    raise RuntimeError("no waveform returned")
                audio = torch.cat([chunk["tts_speech"].cpu() for chunk in chunks], dim=-1)
                torchaudio.save(str(temp), audio, model.sample_rate)
                if not valid_wav(temp):
                    raise RuntimeError("generated waveform failed validation")
                os.replace(temp, target)
                generated += 1
                status.write(json.dumps({"utt_id": row["utt_id"], "ok": True}, ensure_ascii=False) + "\n")
            except Exception as error:
                failed += 1
                temp.unlink(missing_ok=True)
                status.write(json.dumps({
                    "utt_id": row["utt_id"], "ok": False,
                    "error": f"{type(error).__name__}: {error}",
                }, ensure_ascii=False) + "\n")
            if (generated + skipped + failed) % 100 == 0:
                print(
                    f"[shard {args.shard}/{args.num_shards}] processed={generated + skipped + failed}/"
                    f"{len(assigned)} generated={generated} skipped={skipped} failed={failed}",
                    flush=True,
                )
    print(f"[done] shard={args.shard} generated={generated} skipped={skipped} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
