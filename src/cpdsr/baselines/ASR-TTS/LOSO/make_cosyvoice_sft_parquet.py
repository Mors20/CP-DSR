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
import shutil
from pathlib import Path

import pandas as pd
import torch


def read_map(path, keep_rest=False):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, value = line.split(maxsplit=1)
        result[key] = value if keep_rest else value.split()[0]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_dir", required=True)
    parser.add_argument("--des_dir", required=True)
    parser.add_argument("--rows_per_file", type=int, default=500)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    src = Path(args.src_dir)
    dst = Path(args.des_dir)
    wav = read_map(src / "wav.scp")
    text = read_map(src / "text", keep_rest=True)
    utt2spk = read_map(src / "utt2spk")
    utt_embedding = _cpdsr_checkpoint_load(src / "utt2embedding.pt", map_location="cpu")
    spk_embedding = _cpdsr_checkpoint_load(src / "spk2embedding.pt", map_location="cpu")
    speech_token = _cpdsr_checkpoint_load(src / "utt2speech_token.pt", map_location="cpu")
    utts = sorted(wav)
    for mapping, name in [
        (text, "text"),
        (utt2spk, "utt2spk"),
        (utt_embedding, "utt2embedding"),
        (speech_token, "utt2speech_token"),
    ]:
        missing = set(utts) - set(mapping)
        if missing:
            raise RuntimeError(f"{name} missing {len(missing)} utterances")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    parquet_paths = []
    utt2parquet = {}
    spk2parquet = {}
    total = 0
    for index, start in enumerate(range(0, len(utts), args.rows_per_file)):
        batch = utts[start : start + args.rows_per_file]
        path = dst / f"parquet_{index:09d}.tar"
        frame = pd.DataFrame(
            {
                "utt": batch,
                "audio_data": [Path(wav[u]).read_bytes() for u in batch],
                "wav": [wav[u] for u in batch],
                "text": [text[u] for u in batch],
                "spk": [utt2spk[u] for u in batch],
                "utt_embedding": [utt_embedding[u] for u in batch],
                "spk_embedding": [spk_embedding[utt2spk[u]] for u in batch],
                "speech_token": [speech_token[u] for u in batch],
            }
        )
        frame.to_parquet(path, index=False)
        got = len(pd.read_parquet(path, columns=["utt"]))
        if got != len(batch):
            raise RuntimeError(f"parquet row mismatch: {path}: {got} != {len(batch)}")
        total += got
        parquet_paths.append(str(path))
        utt2parquet.update({u: str(path) for u in batch})
        for u in batch:
            spk2parquet[utt2spk[u]] = str(path)
    if total != len(utts):
        raise RuntimeError(f"total parquet rows {total} != {len(utts)}")
    (dst / "data.list").write_text("".join(p + "\n" for p in parquet_paths))
    (dst / "utt2data.json").write_text(json.dumps(utt2parquet, indent=2))
    (dst / "spk2data.json").write_text(json.dumps(spk2parquet, indent=2))
    (dst / "VALIDATED.json").write_text(
        json.dumps({"rows": total, "files": len(parquet_paths)}, indent=2) + "\n"
    )
    print(json.dumps({"rows": total, "files": len(parquet_paths)}))


if __name__ == "__main__":
    main()
