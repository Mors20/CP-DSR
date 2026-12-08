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
import re
from prepare import atomic_text, md5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["latest", "bundle"])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--source", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--data", type=Path)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    if args.action == "latest":
        import torch
        candidates = sorted((args.ckpt / "llm").glob("epoch_*_whole.pt"), key=lambda p: int(re.search(r"epoch_(\d+)", p.name).group(1)), reverse=True)
        for candidate in candidates:
            try:
                state = _cpdsr_checkpoint_load(candidate, map_location="cpu")
                assert int(state["epoch"]) == int(re.search(r"epoch_(\d+)", candidate.name).group(1))
                assert len(state) > 200
                print(candidate)
                return
            except Exception as exc:
                print(f"Skip incomplete checkpoint {candidate}: {exc}", file=__import__('sys').stderr)
        print(args.base / "llm.pt")
    elif args.action == "bundle":
        import torch
        args.out.mkdir(parents=True, exist_ok=True)
        target = args.out / "llm.pt"
        if not (args.out / "BUNDLED.json").exists():
            state = _cpdsr_checkpoint_load(args.source, map_location="cpu")
            epoch, step = state.pop("epoch"), state.pop("step")
            assert len(state) > 200 and all(isinstance(v, torch.Tensor) for v in state.values())
            tmp = target.with_name(f".llm.{os.getpid()}.tmp")
            torch.save(state, tmp)
            os.replace(tmp, target)
            for path in args.base.iterdir():
                if path.name != "llm.pt":
                    dest = args.out / path.name
                    if not dest.exists() and not dest.is_symlink():
                        dest.symlink_to(path, target_is_directory=path.is_dir())
            atomic_text(args.out / "BUNDLED.json", json.dumps({"source": str(args.source), "epoch": epoch, "step": step}) + "\n")


if __name__ == "__main__":
    main()
