"""Reconstruct TORGO speech from the patient's waveform."""
import argparse
import gc
import json
import random
from pathlib import Path

import numpy as np
import torch

from infer_full import (
    _cpdsr_argument_resolver, _cpdsr_checkpoint_load, build_from_ckpt,
    load_cosy_components, load_cosy_full, read_audio_16k, decode_tokens,
    generate_prefix_tokens,
)
from release_paths import resolve_records


def sources(args):
    if args.source:
        yield args.source
        return
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield resolve_records(json.loads(line)["src"], anchor=__file__)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source")
    inputs.add_argument("--manifest")
    for name in ("ckpt", "w2v_ckpt", "cosy_root", "cosy_model", "out"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--max_speech", type=int, default=560)
    p.add_argument("--speech_sampling", type=int, default=25)
    p.add_argument("--limit", type=int, default=0)
    args = _cpdsr_argument_resolver(p.parse_args(), anchor=__file__)
    if args.limit < 0 or args.max_speech < 2 or args.speech_sampling < 1:
        p.error("Invalid limit, sampling count or token budget")
    paths = list(sources(args))
    paths = paths[:args.limit] if args.limit else paths
    if not paths or any(not Path(path).is_file() for path in paths):
        raise ValueError("Missing source audio")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {out}")
    ck = _cpdsr_checkpoint_load(args.ckpt, map_location="cpu")
    lm, tokenizer = load_cosy_components(args.cosy_model, args.cosy_root, "cuda")
    model, enc, front, blank, vocab, mode, _, _, _, _, alpha = build_from_ckpt(
        lm, ck, "cuda", args.w2v_ckpt)
    del ck, tokenizer, lm
    rows = []
    with torch.inference_mode():
        for i, src in enumerate(paths):
            seed = 12000 + i
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            wave = read_audio_16k(src)
            text, ids = generate_prefix_tokens(
                model, enc, front, wave, "cuda", blank, mode, vocab,
                args.max_speech, 1, speech_sampling=args.speech_sampling, alpha_head=alpha)
            if not ids:
                raise RuntimeError(f"No speech tokens for {src}")
            rows.append((src, text, ids))
    del model, enc, front, alpha
    gc.collect()
    torch.cuda.empty_cache()
    cosy = load_cosy_full(args.cosy_model, args.cosy_root)
    cosy.model.llm = None
    with (out / "metadata.jsonl").open("x", encoding="utf-8") as f:
        for i, (src, text, ids) in enumerate(rows):
            tag = f"{i:04d}"
            wav = out / f"{tag}_full.wav"
            decode_tokens(cosy, ids, src, str(wav))
            f.write(json.dumps(dict(tag=tag, src=src, gen_text=text, pred_len=len(ids),
                                    at_cap=len(ids) == args.max_speech, full_wav=str(wav))) + "\n")


if __name__ == "__main__":
    main()
