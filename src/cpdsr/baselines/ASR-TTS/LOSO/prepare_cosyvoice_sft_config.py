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
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"expected one occurrence of {old!r}, got {text.count(old)}")
    return text.replace(old, new, 1)


def replace_first(text, old, new, expected_count):
    if text.count(old) != expected_count:
        raise RuntimeError(
            f"expected {expected_count} occurrences of {old!r}, got {text.count(old)}"
        )
    return text.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=0)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    text = Path(args.base).read_text(encoding="utf-8")
    text = replace_once(
        text,
        "use_spk_embedding: False # change to True during sft",
        "use_spk_embedding: True # fixed Piper target speaker SFT",
    )
    text = replace_first(
        text, "    max_epoch: 200", f"    max_epoch: {args.epochs}", expected_count=2
    )
    text = replace_first(
        text, "    log_interval: 100", "    log_interval: 10", expected_count=2
    )
    Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
