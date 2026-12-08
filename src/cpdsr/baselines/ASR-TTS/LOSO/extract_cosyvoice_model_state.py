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
import os
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    source = Path(args.input)
    output = Path(args.output)
    state = _cpdsr_checkpoint_load(source, map_location="cpu")
    for key in ("epoch", "step"):
        state.pop(key, None)
    if not state or any(not isinstance(key, str) for key in state):
        raise RuntimeError(f"invalid CosyVoice state dict: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    torch.save(state, temporary)
    check = _cpdsr_checkpoint_load(temporary, map_location="cpu")
    if set(check) != set(state) or "epoch" in check or "step" in check:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"failed to validate extracted state: {temporary}")
    os.replace(temporary, output)
    print(f"saved {output} with {len(state)} tensors")


if __name__ == "__main__":
    main()
