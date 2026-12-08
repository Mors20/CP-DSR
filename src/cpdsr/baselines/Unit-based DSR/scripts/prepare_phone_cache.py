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
import re
from pathlib import Path

import cmudict


ARPABET = (
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG "
    "OW OY P R S SH T TH UH UW V W Y Z ZH"
).split()
PHONE_TO_ID = {phone: index + 1 for index, phone in enumerate(ARPABET)}
PHONE_TO_ID["<unk>"] = len(PHONE_TO_ID) + 1
STRESS = re.compile(r"[0-2]$")
WORDS = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected", type=int, default=148056)
    return _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        False: (out_dir / "train_libri.jsonl").open("w", encoding="utf-8"),
        True: (out_dir / "train_torgo.jsonl").open("w", encoding="utf-8"),
    }
    pronunciations = cmudict.dict()
    counts = {
        "total": 0,
        "libri": 0,
        "torgo": 0,
        "errors": 0,
        "ctc_too_long": 0,
        "words": 0,
        "oov_words": 0,
    }
    try:
        for input_path in args.inputs:
            with open(input_path, encoding="utf-8") as source:
                for line in source:
                    row = _cpdsr_json_loads(line)
                    counts["total"] += 1
                    if "error" in row:
                        counts["errors"] += 1
                        continue
                    phones = []
                    for word in WORDS.findall(row.get("text_norm", "")):
                        counts["words"] += 1
                        variants = pronunciations.get(word.lower())
                        if not variants:
                            counts["oov_words"] += 1
                            phones.append(PHONE_TO_ID["<unk>"])
                            continue
                        for symbol in variants[0]:
                            symbol = STRESS.sub("", symbol.upper())
                            phones.append(PHONE_TO_ID.get(symbol, PHONE_TO_ID["<unk>"]))
                    if not phones:
                        phones = [PHONE_TO_ID["<unk>"]]
                    if len(phones) > len(row["src_token"]):
                        counts["ctc_too_long"] += 1
                    row["phone_token"] = phones
                    is_torgo = bool(row["is_torgo"])
                    counts["torgo" if is_torgo else "libri"] += 1
                    outputs[is_torgo].write(json.dumps(row, ensure_ascii=True) + "\n")
    finally:
        for output in outputs.values():
            output.close()

    vocab = {"blank": 0, **PHONE_TO_ID}
    with (out_dir / "phone_vocab.json").open("w", encoding="utf-8") as output:
        json.dump(vocab, output, indent=2, sort_keys=True)
    with (out_dir / "stats.json").open("w", encoding="utf-8") as output:
        json.dump(counts, output, indent=2, sort_keys=True)
    print(json.dumps(counts, sort_keys=True), flush=True)
    if counts["total"] != args.expected or counts["errors"]:
        raise RuntimeError(f"cache validation failed: {counts}")


if __name__ == "__main__":
    main()
