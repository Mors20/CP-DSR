"""CP-DSR release core: CosyVoice2 Flow/HiFT waveform decode helpers.

Every surviving symbol below is copied VERBATIM (byte-identical) from
  AtyRecon/infer_cosyvoice_xattn_v6_speechonly_samples.py
kept symbols: read_audio_16k, normalize_for_listen, write_wav, load_cosy_full,
  decode_tokens.

Removed relative to the source: ckarg, build_model_from_ckpt, select_torgo_rows,
greedy_speech_only, main, the __main__ guard, and the imports they alone used
(argparse, json, time, path_config, and the entire
train_cosyvoice_xattn_text_token_v6 import -- that module is not shipped and none
of the kept functions touch it).
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch



def read_audio_16k(path):
    import scipy.signal

    y, sr = sf.read(path, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if sr != 16000:
        g = np.gcd(sr, 16000)
        y = scipy.signal.resample_poly(y, 16000 // g, sr // g).astype(np.float32)
    peak = max(float(np.max(np.abs(y))) if y.size else 0.0, 1e-6)
    if peak > 1.0:
        y = y / peak
    return y


def normalize_for_listen(wav, sr, target_rms=0.08, pad_ms=200):
    wav = np.asarray(wav, np.float32).reshape(-1)
    if wav.size == 0:
        wav = np.zeros(int(sr * 0.2), np.float32)
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms > 1e-5:
        wav = wav * min(target_rms / rms, 12.0)
    peak = max(float(np.max(np.abs(wav))) if wav.size else 0.0, 1e-6)
    if peak > 0.98:
        wav = wav / peak * 0.98
    pad = np.zeros(int(sr * pad_ms / 1000), np.float32)
    return np.concatenate([pad, wav, pad])


def write_wav(path, wav, sr, listen_copy=True):
    wav = np.asarray(wav, np.float32).reshape(-1)
    peak = max(float(np.max(np.abs(wav))) if wav.size else 0.0, 1e-6)
    raw = wav / peak * 0.98 if peak > 0.98 else wav
    sf.write(path, raw, sr)
    if listen_copy:
        root, ext = os.path.splitext(path)
        sf.write(root + "_listen" + ext, normalize_for_listen(wav, sr), sr)


def load_cosy_full(model_dir, cosy_root):
    sys.path.insert(0, cosy_root)
    from cosyvoice.cli.cosyvoice import CosyVoice2

    return CosyVoice2(model_dir, fp16=False)


@torch.no_grad()
def decode_tokens(cosy, token_ids, emb_wav, out_path, prompt_wav=None):
    dev = cosy.model.device
    token = torch.tensor(token_ids, dtype=torch.int32, device=dev).reshape(1, -1)
    emb = cosy.frontend._extract_spk_embedding(emb_wav).to(dev)
    if prompt_wav:
        prompt_token, _ = cosy.frontend._extract_speech_token(prompt_wav)
        prompt_feat, _ = cosy.frontend._extract_speech_feat(prompt_wav)
    else:
        prompt_token = torch.zeros(1, 0, dtype=torch.int32, device=dev)
        prompt_feat = torch.zeros(1, 0, 80, dtype=torch.float32, device=dev)
    outs = list(cosy.model.tts(
        source_speech_token=token,
        flow_embedding=emb,
        flow_prompt_speech_token=prompt_token,
        prompt_speech_feat=prompt_feat,
        stream=False,
        speed=1.0,
    ))
    wav = outs[0]["tts_speech"].detach().cpu().float().view(-1).numpy()
    write_wav(out_path, wav, cosy.sample_rate, listen_copy=True)
