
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
import os
from pathlib import Path

import torch

from ctc_frontend import FrozenCTCFrontend
from train_stage2 import cache_path, read_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ctc-checkpoint", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--manifest", action="append", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    device = torch.device("cuda")
    frontend = FrozenCTCFrontend(args.ctc_checkpoint, device)
    paths = sorted({row["src"] for manifest in args.manifest for row in read_rows(manifest)})
    paths = paths[args.shard :: args.shards]
    missing = [
        path
        for path in paths
        if not cache_path(args.cache_dir, "ctc_frame_average", path).exists()
    ]
    print(
        f"shard={args.shard}/{args.shards} total={len(paths)} missing={len(missing)}",
        flush=True,
    )
    completed = 0
    for start in range(0, len(missing), args.batch_size):
        batch = missing[start : start + args.batch_size]
        features = frontend.encode_files(batch, device)
        for path, value in zip(batch, features):
            target = cache_path(args.cache_dir, "ctc_frame_average", path)
            if target.exists():
                continue
            cpu = value.detach().to(dtype=torch.float16, device="cpu")
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            torch.save(cpu, temporary)
            os.replace(temporary, target)
        completed += len(batch)
        if completed % 256 == 0 or completed == len(missing):
            print(f"completed={completed}/{len(missing)}", flush=True)


if __name__ == "__main__":
    main()
