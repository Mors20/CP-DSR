#!/usr/bin/env python3
"""Add official MaskGCT English phoneme IDs to an existing JSONL split."""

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
import sys
from pathlib import Path


def setup_maskgct_g2p(amphion_root):
    from espeakng_loader import get_data_path, get_library_path

    os.environ["ESPEAK_DATA_PATH"] = get_data_path()
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(get_library_path())

    import LangSegment

    if not hasattr(LangSegment, "setfilters"):
        LangSegment.setfilters = lambda *args, **kwargs: None

    amphion_root = os.path.abspath(amphion_root)
    if amphion_root not in sys.path:
        sys.path.insert(0, amphion_root)
    old_cwd = os.getcwd()
    os.chdir(amphion_root)
    try:
        from models.tts.maskgct.g2p.g2p import PhonemeBpeTokenizer

        vocab_path = os.path.join(
            amphion_root, "models", "tts", "maskgct", "g2p", "g2p", "vocab.json"
        )
        tokenizer = PhonemeBpeTokenizer(vocab_path)
    finally:
        os.chdir(old_cwd)
    return tokenizer


def content_digest(row):
    payload = "\0".join(
        str(row.get(k, "")) for k in ("src", "text", "text_norm", "tgt", "group")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def convert_one(tokenizer, src, dst):
    cache = {}
    rows = empty = bad = 0
    src_digest = hashlib.sha256()
    dst_digest = hashlib.sha256()
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    tmp = dst + ".tmp"
    with open(src, "r", encoding="utf-8") as fi, open(tmp, "w", encoding="utf-8") as fo:
        for line_no, line in enumerate(fi, 1):
            line = line.strip()
            if not line:
                continue
            row = _cpdsr_json_loads(line)
            text = str(row.get("text_norm") or row.get("text") or "").strip()
            if not text:
                empty += 1
                continue
            key = text
            if key not in cache:
                try:
                    phones, ids = tokenizer.tokenize(text, sentence=None, language="en")
                except Exception as exc:
                    raise RuntimeError(
                        f"G2P failed at {src}:{line_no}, text={text!r}"
                    ) from exc
                ids = [int(x) for x in ids]
                if not ids or min(ids) < 0 or max(ids) >= 363:
                    bad += 1
                    raise ValueError(
                        f"invalid MaskGCT phone IDs at {src}:{line_no}: {ids}"
                    )
                cache[key] = (phones, ids)
            phones, ids = cache[key]
            digest = content_digest(row)
            src_digest.update((digest + "\n").encode("ascii"))
            row["maskgct_phones"] = phones
            row["phone_ids"] = ids
            row["phone_tokenizer"] = "MaskGCT-PhonemeBpeTokenizer-en"
            dst_digest.update((content_digest(row) + "\n").encode("ascii"))
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
            if rows % 10000 == 0:
                print(
                    f"[prepare] {os.path.basename(src)} rows={rows} unique_text={len(cache)}",
                    flush=True,
                )
    os.replace(tmp, dst)
    if src_digest.hexdigest() != dst_digest.hexdigest():
        raise RuntimeError("split-content digest changed while adding phoneme labels")
    print(
        f"[done] src={src} dst={dst} rows={rows} unique_text={len(cache)} "
        f"empty={empty} bad={bad} split_sha256={src_digest.hexdigest()}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amphion_root", required=True)
    ap.add_argument("--src", action="append", required=True)
    ap.add_argument("--dst", action="append", required=True)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    if len(args.src) != len(args.dst):
        raise ValueError("--src and --dst counts differ")
    tokenizer = setup_maskgct_g2p(args.amphion_root)
    if len(tokenizer.vocab) != 363:
        raise RuntimeError(f"unexpected MaskGCT phone vocab: {len(tokenizer.vocab)}")
    for src, dst in zip(args.src, args.dst):
        convert_one(tokenizer, src, dst)


if __name__ == "__main__":
    main()
