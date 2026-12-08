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
import hashlib
import json
from pathlib import Path


def load_unique(path):
    pairs = {}
    for line in Path(path).open(encoding="utf-8"):
        row = _cpdsr_json_loads(line)
        text = " ".join(
            str(row.get("text") or row.get("text_norm") or "").lower().split()
        )
        target = str(row["tgt"])
        if text:
            pairs[(text, target)] = row
    return [pairs[key] for key in sorted(pairs)]


def write_kaldi(rows, output, prefix):
    output.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in rows:
        text = " ".join(
            str(row.get("text") or row.get("text_norm")).lower().split()
        )
        target = str(row["tgt"])
        digest = hashlib.sha1(f"{text}\0{target}".encode()).hexdigest()[:16]
        entries.append((f"{prefix}_{digest}", target, text))
    (output / "wav.scp").write_text(
        "".join(f"{utt} {wav}\n" for utt, wav, _ in entries), encoding="utf-8"
    )
    (output / "text").write_text(
        "".join(f"{utt} {text}\n" for utt, _, text in entries), encoding="utf-8"
    )
    (output / "utt2spk").write_text(
        "".join(f"{utt} piper_fixed\n" for utt, _, _ in entries), encoding="utf-8"
    )
    (output / "spk2utt").write_text(
        "piper_fixed " + " ".join(utt for utt, _, _ in entries) + "\n",
        encoding="utf-8",
    )
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--dev_manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fold", required=True)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    root = Path(args.output)
    train = write_kaldi(load_unique(args.train_manifest), root / "train", f"{args.fold}_tr")
    dev = write_kaldi(load_unique(args.dev_manifest), root / "dev", f"{args.fold}_cv")
    missing = [wav for _, wav, _ in train + dev if not Path(wav).is_file()]
    report = {
        "fold": args.fold,
        "train_unique_text_target_pairs": len(train),
        "dev_unique_text_target_pairs": len(dev),
        "missing_target_wavs": len(missing),
    }
    (root / "manifest_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    if missing:
        raise RuntimeError(f"missing {len(missing)} target wavs")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
