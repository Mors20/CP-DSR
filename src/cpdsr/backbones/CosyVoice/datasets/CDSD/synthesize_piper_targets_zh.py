#!/usr/bin/env python3
"""Create deterministic, transcript-deduplicated Mandarin Piper targets."""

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
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import scipy.io.wavfile
import scipy.signal


VOICE = None
SYNTHESIS_CONFIG = None
MODEL_PATH = None
OUTPUT_DIR = None
SAMPLE_RATE = 16000


def text_key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def valid_wav(path):
    try:
        rate, audio = scipy.io.wavfile.read(path, mmap=True)
        return rate == SAMPLE_RATE and audio.size >= 1600
    except (OSError, ValueError):
        return False


def init_worker(model_path, output_dir, threads):
    global VOICE, SYNTHESIS_CONFIG, MODEL_PATH, OUTPUT_DIR
    import onnxruntime as ort
    from piper.config import SynthesisConfig
    from piper.voice import PiperVoice

    MODEL_PATH = model_path
    OUTPUT_DIR = output_dir
    # Keep Piper's Mandarin g2pW resource beside the voice directory so workers
    # never attempt a network download during synthesis.
    download_dir = Path(MODEL_PATH).parent.parent
    VOICE = PiperVoice.load(MODEL_PATH, use_cuda=False, download_dir=download_dir)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    VOICE.session = ort.InferenceSession(
        MODEL_PATH, sess_options=options, providers=["CPUExecutionProvider"]
    )
    SYNTHESIS_CONFIG = SynthesisConfig(length_scale=1.0, noise_scale=0.667, noise_w_scale=0.8)


def synthesize(item):
    key, text = item
    output = Path(OUTPUT_DIR) / f"{key}.wav"
    if valid_wav(output):
        return key, "skipped", None
    temp = output.with_suffix(f".tmp.{os.getpid()}.wav")
    try:
        chunks = list(VOICE.synthesize(text, syn_config=SYNTHESIS_CONFIG))
        if not chunks:
            raise RuntimeError("Piper returned no audio chunks")
        rate = int(chunks[0].sample_rate)
        audio = np.concatenate([
            np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16) for chunk in chunks
        ])
        if rate != SAMPLE_RATE:
            audio = scipy.signal.resample_poly(audio.astype(np.float32), SAMPLE_RATE, rate)
        audio = np.clip(audio, -32768, 32767).astype(np.int16)
        scipy.io.wavfile.write(temp, SAMPLE_RATE, audio)
        if not valid_wav(temp):
            raise RuntimeError("invalid synthesized wav")
        os.replace(temp, output)
        return key, "generated", None
    except Exception as error:
        temp.unlink(missing_ok=True)
        return key, "failed", f"{type(error).__name__}: {error}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-manifest-dir", type=Path, required=True)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--synthesis-only", action="store_true")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_manifest_dir.mkdir(parents=True, exist_ok=True)
    rows_by_manifest = {}
    unique_text = {}
    for manifest in args.manifests:
        rows = [_cpdsr_json_loads(line) for line in manifest.open(encoding="utf-8")]
        rows_by_manifest[manifest] = rows
        for row in rows:
            text = row.get("text_norm") or row.get("text") or ""
            if not text:
                raise ValueError(f"empty text in {manifest}: {row}")
            unique_text[text_key(text)] = text

    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")
    all_unique = unique_text
    unique_text = {
        key: text for key, text in all_unique.items()
        if int(key, 16) % args.shard_count == args.shard_index
    }
    print(
        f"[data] rows={sum(map(len, rows_by_manifest.values()))} "
        f"all_unique_text={len(all_unique)} shard={args.shard_index}/{args.shard_count} "
        f"shard_unique_text={len(unique_text)}",
        flush=True,
    )
    counts = {"generated": 0, "skipped": 0, "failed": 0}
    context = get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=context,
        initializer=init_worker,
        initargs=(str(args.model), str(args.output_dir), args.threads_per_worker),
    ) as executor:
        futures = [executor.submit(synthesize, item) for item in sorted(unique_text.items())]
        for index, future in enumerate(as_completed(futures), 1):
            key, status, error = future.result()
            counts[status] += 1
            if error:
                print(f"[error] {key}: {error}", flush=True)
            if index % 500 == 0:
                print(f"[progress] {index}/{len(futures)} {counts}", flush=True)
    if counts["failed"]:
        raise RuntimeError(f"Piper synthesis failed for {counts['failed']} transcripts")

    shard_marker = args.output_manifest_dir / (
        f"PIPER_SHARD_{args.shard_index}_OF_{args.shard_count}_COMPLETE"
    )
    shard_marker.touch()
    if args.synthesis_only:
        print(f"[done] {counts} marker={shard_marker}", flush=True)
        return

    for source, rows in rows_by_manifest.items():
        output = args.output_manifest_dir / source.name.replace(".jsonl", "_piper.jsonl")
        with output.open("w", encoding="utf-8") as handle:
            for original in rows:
                row = dict(original)
                text = row.get("text_norm") or row.get("text")
                row["tgt"] = str(args.output_dir / f"{text_key(text)}.wav")
                row["target_type"] = "piper_zh_CN-chaowen-medium_dedup_by_text"
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[manifest] {output} rows={len(rows)}", flush=True)
    (args.output_manifest_dir / "PIPER_TARGETS_COMPLETE").touch()
    print(f"[done] {counts}", flush=True)


if __name__ == "__main__":
    main()
