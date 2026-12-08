#!/usr/bin/env python3
"""Audit GPT-SoVITS v2 decoding without target text or phoneme leakage."""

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
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch


class DictToAttrRecursive(dict):
    def __init__(self, data):
        super().__init__()
        for key, value in data.items():
            if isinstance(value, dict):
                value = DictToAttrRecursive(value)
            self[key] = value
            setattr(self, key, value)


def load_jsonl(path, limit=0):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(_cpdsr_json_loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def load_wav(path, sr):
    wav, source_sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(1)
    if source_sr != sr:
        wav = librosa.resample(wav, orig_sr=source_sr, target_sr=sr)
    return np.asarray(wav, np.float32)


@torch.no_grad()
def decode_semantic_only(model, codes, refer, noise_scale=0.1):
    """Run the official v2 decoder with a one-token content-free text branch."""
    refer_lengths = torch.tensor([refer.size(2)], device=refer.device)
    refer_mask = torch.unsqueeze(
        model.module_commons.sequence_mask(refer_lengths, refer.size(2)), 1
    ).to(refer.dtype)
    ge = model.ref_enc(refer[:, :704] * refer_mask, refer_mask)

    quantized = model.quantizer.decode(codes)
    if model.semantic_frame_rate == "25hz":
        quantized = torch.nn.functional.interpolate(
            quantized, size=quantized.shape[-1] * 2, mode="nearest"
        )
    semantic_lengths = torch.tensor(
        [quantized.shape[-1]], dtype=torch.long, device=codes.device
    )
    dummy_text = torch.zeros((1, 1), dtype=torch.long, device=codes.device)
    dummy_lengths = torch.ones((1,), dtype=torch.long, device=codes.device)
    _, mean, logs, y_mask, _, _ = model.enc_p(
        quantized,
        semantic_lengths,
        dummy_text,
        dummy_lengths,
        ge,
        test=1,
    )
    z_p = mean + torch.randn_like(mean) * torch.exp(logs) * noise_scale
    z = model.flow(z_p, y_mask, g=ge, reverse=True)
    return model.dec(z * y_mask, g=ge)[0, 0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpt_sovits", required=True)
    parser.add_argument("--sovits_ckpt", required=True)
    parser.add_argument("--hubert", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt_manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    root = os.path.abspath(args.gpt_sovits)
    sys.path[:0] = [root, os.path.join(root, "GPT_SoVITS")]
    from feature_extractor import cnhubert
    from module import commons
    from module.mel_processing import spectrogram_torch
    from module.models import SynthesizerTrn
    device = torch.device(args.device)
    checkpoint = _cpdsr_checkpoint_load(args.sovits_ckpt, map_location="cpu", weights_only=False)
    hps = DictToAttrRecursive(checkpoint["config"])
    hps.model.semantic_frame_rate = "25hz"
    hps.model.version = "v2"
    model = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    )
    model.load_state_dict(checkpoint["weight"], strict=False)
    model.module_commons = commons
    model.eval().to(device)

    cnhubert.cnhubert_base_path = args.hubert
    ssl_model = cnhubert.get_model().eval().to(device)
    for parameter in ssl_model.parameters():
        parameter.requires_grad = False

    rows = load_jsonl(args.manifest, args.limit)
    prompt = load_jsonl(args.prompt_manifest, 1)[0]
    prompt_wav = torch.from_numpy(load_wav(prompt["tgt"], hps.data.sampling_rate))
    prompt_spec = spectrogram_torch(
        prompt_wav.unsqueeze(0),
        hps.data.filter_length,
        hps.data.sampling_rate,
        hps.data.hop_length,
        hps.data.win_length,
        center=False,
    ).to(device)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = open(out / "metadata.jsonl", "w", encoding="utf-8")
    for index, row in enumerate(rows):
        wav16 = torch.from_numpy(load_wav(row["tgt"], 16000)).to(device)
        ssl = cnhubert.get_content(ssl_model, wav16)
        codes = model.extract_latent(ssl)
        audio = decode_semantic_only(model, codes, prompt_spec)
        tag = f"{index:04d}_{Path(row['src']).stem}"
        path = out / f"{tag}.wav"
        sf.write(path, audio.float().cpu().numpy(), hps.data.sampling_rate)
        record = {
            "tag": tag,
            "wav": str(path),
            "src": row["src"],
            "tgt": row["tgt"],
            "ref": row.get("text_norm") or row.get("text") or "",
            "semantic_frames": int(codes.shape[-1]),
            "target_phoneme_ids_used": False,
            "target_phoneme_length_used": False,
        }
        metadata.write(json.dumps(record, ensure_ascii=False) + "\n")
        metadata.flush()
        print(f"[{index + 1}/{len(rows)}] {tag} semantic={codes.shape[-1]}", flush=True)
    metadata.close()
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
