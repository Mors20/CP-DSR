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
import logging
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from infer_wav import (
    _deduplicate,
    _extract_spk_embedding,
    _load_audio_as_mono,
    _load_models,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--reference-wav", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--lm-checkpoint", required=True)
    p.add_argument("--quantizer-checkpoint", required=True)
    p.add_argument("--hift-checkpoint", required=True)
    p.add_argument("--ssl-model", default=None, help="Local WavLM-large directory for offline inference")
    p.add_argument("--shard-id", type=int, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    p.add_argument("--beam-size", type=int, default=10)
    p.add_argument("--n-timesteps", type=int, default=32)
    p.add_argument("--max-token-ratio", type=float, default=5.0)
    args = _cpdsr_argument_resolver(p.parse_args(), anchor=__file__)
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        p.error('require num-shards > 0 and 0 <= shard-id < num-shards')
    return args


def valid_completed(record):
    if record.get('error') or not record.get('wav'):
        return False
    try:
        wave, rate = sf.read(record['wav'], dtype='float32')
        return bool(rate > 0 and wave.size > 0 and np.isfinite(wave).all()
                    and np.max(np.abs(wave)) > 1e-6)
    except (OSError, RuntimeError, ValueError):
        return False


@torch.inference_mode()
def main():
    args = parse_args()
    logging.getLogger().setLevel(logging.WARNING)
    device = torch.device("cuda")
    lm, quantizer, hift, sample_rate = _load_models(
        args.config, args.lm_checkpoint, args.quantizer_checkpoint,
        args.hift_checkpoint, device, ssl_model=args.ssl_model,
    )
    spk_embed = _extract_spk_embedding(args.reference_wav, device)

    rows = []
    with open(args.manifest, encoding="utf-8") as f:
        for index, line in enumerate(f):
            if index % args.num_shards == args.shard_id:
                rows.append((index, _cpdsr_json_loads(line)))

    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    completed = set()
    latest = {}
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as f:
            latest = {record['index']: record for line in f if line.strip()
                      for record in [_cpdsr_json_loads(line)]}
            completed = {index for index, record in latest.items() if valid_completed(record)}
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    with metadata_path.open("a", encoding="utf-8") as meta:
        for local_index, (index, row) in enumerate(rows):
            if index in completed:
                continue
            result = {
                "index": index, "src": row["src"], "text_norm": row["text_norm"],
                "group": row["group"], "wav": str(output_dir / f"{index:04d}.wav"),
            }
            try:
                wav = _load_audio_as_mono(row["src"], 16000).to(device).unsqueeze(0)
                wav_len = torch.tensor([wav.shape[1]], dtype=torch.long, device=device)
                _, src_token, src_len = quantizer.quantize(wav, wav_len)
                raw_src_tokens = int(src_len.item())
                source_ids, _ = _deduplicate(src_token[0, :raw_src_tokens].tolist())
                src_token = torch.tensor(source_ids, dtype=torch.long, device=device).unsqueeze(0)
                src_len = torch.tensor([len(source_ids)], dtype=torch.long, device=device)
                emitted = [
                    int(token)
                    for token in lm.inference(
                        src_token,
                        src_len,
                        beam_size=args.beam_size,
                        max_token_ratio=args.max_token_ratio,
                    )
                ]
                if not emitted:
                    raise RuntimeError("empty AR output")
                collapsed, _ = _deduplicate(emitted)
                tgt = torch.tensor(collapsed, dtype=torch.long, device=device).unsqueeze(0)
                tgt_len = torch.tensor([tgt.shape[1]], dtype=torch.long, device=device)
                mel, _ = quantizer.synthesize(
                    quant_indices=tgt, feature_lengths=tgt_len, spk_embed=spk_embed,
                    full_cfg=0.0, cond_cfg=1.0, spk_cfg=1.0,
                    n_timesteps=args.n_timesteps, total_duration=None, use_source_duration=False,
                )
                audio, _ = hift.inference(
                    speech_feat=mel.transpose(1, 2),
                    cache_source=torch.zeros(1, 1, 0, device=device),
                )
                sf.write(result["wav"], audio.squeeze(0).cpu().numpy(), sample_rate)
                result.update(raw_src_tokens=raw_src_tokens, src_tokens=int(src_len.item()), emitted_tokens=len(emitted),
                              collapsed_tokens=len(collapsed), error=None)
                if not valid_completed(result):
                    raise RuntimeError('invalid generated audio')
            except Exception as exc:
                result["error"] = repr(exc)
                failures += 1
            meta.write(json.dumps(result, ensure_ascii=True) + "\n")
            meta.flush()
            latest[index] = result
            if (local_index + 1) % 10 == 0:
                print(f"shard={args.shard_id} processed={local_index + 1}/{len(rows)}", flush=True)
    compact = metadata_path.with_suffix(metadata_path.suffix + '.tmp')
    with compact.open('w', encoding='utf-8') as handle:
        for index in sorted(latest):
            handle.write(json.dumps(latest[index], ensure_ascii=True) + '\n')
    compact.replace(metadata_path)
    if failures:
        raise RuntimeError(f'{failures} utterances failed; rerun to retry incomplete outputs')


if __name__ == "__main__":
    main()
