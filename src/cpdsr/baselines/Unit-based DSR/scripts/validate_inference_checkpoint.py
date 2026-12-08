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

import torch
from hyperpyyaml import load_hyperpyyaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    with open(args.config, encoding="utf-8") as source:
        model = load_hyperpyyaml(source)["lm"]
    state = _cpdsr_checkpoint_load(args.checkpoint, map_location="cpu")
    model.load_state_dict(state, strict=True)
    print(f"strict_load_ok tensors={len(state)}", flush=True)


if __name__ == "__main__":
    main()
