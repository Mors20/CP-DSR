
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
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF

CPDSR_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CPDSR_ROOT / "external" / "F5-TTS" / "src"))
sys.path.insert(0, str(CPDSR_ROOT / "external" / "BigVGAN"))

from f5_tts.model.backbones.dit import DiT
from f5_tts.model.cfm import CFM
import bigvgan

SR, HOP, WIN, N_FFT, N_MELS, VOCAB = 16000, 160, 640, 1024, 80, 512


def make_model():
    dit = DiT(dim=512, depth=9, heads=6, dim_head=64, ff_mult=2.0,
              dropout=0.1, mel_dim=N_MELS, text_num_embeds=VOCAB,
              text_dim=512, text_mask_padding=False,
              text_embedding_average_upsampling=False, conv_layers=2,
              attn_backend="torch", attn_mask_enabled=False,
              checkpoint_activations=True)
    return CFM(transformer=dit, sigma=0.0, audio_drop_prob=0.3,
               cond_drop_prob=0.2, num_channels=N_MELS,
               mel_spec_kwargs=dict(n_fft=N_FFT, hop_length=HOP,
                   win_length=WIN, n_mel_channels=N_MELS,
                   target_sample_rate=SR, mel_spec_type="bigvgan"),
               frac_lengths_mask=(0.7, 1.0))


def duration_frames(path):
    info = sf.info(path)
    return max(16, int(round(info.frames / info.samplerate * SR / HOP)))


def source_16k(path):
    wav, sr = torchaudio.load(path)
    wav = wav.float().mean(0)
    if sr != SR:
        wav = AF.resample(wav, sr, SR)
    return (wav / wav.abs().max().clamp_min(1e-4) * 0.95).clamp(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bigvgan", required=True)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--offset", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--duration_key", choices=["src", "tgt"], default="src")
    ap.add_argument("--reference_key", choices=["", "src", "tgt"], default="")
    ap.add_argument("--cfg_strength", type=float, default=2.0)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    dev = torch.device("cuda:0")
    ck = _cpdsr_checkpoint_load(args.ckpt, map_location="cpu")
    model = make_model().to(dev)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    vocoder = bigvgan.BigVGAN.from_pretrained(args.bigvgan, use_cuda_kernel=False).to(dev)
    vocoder.remove_weight_norm(); vocoder.eval()
    valid = []
    with open(args.units, encoding="utf-8") as f:
        for line in f:
            r = _cpdsr_json_loads(line)
            if not r.get("error") and r.get("src_units"):
                valid.append(r)
    chosen = valid[args.offset:args.offset + args.count]
    out = Path(args.out); (out / "source").mkdir(parents=True, exist_ok=True)
    (out / "recon").mkdir(parents=True, exist_ok=True)
    if args.reference_key:
        (out / "target").mkdir(parents=True, exist_ok=True)
    meta = []
    for i, r in enumerate(chosen):
        frames = duration_frames(r[args.duration_key])
        units = torch.tensor([r["src_units"]], dtype=torch.long, device=dev).clamp(0, VOCAB - 1)
        cond = torch.zeros(1, frames, N_MELS, device=dev)
        with torch.inference_mode():
            mel, _ = model.sample(cond=cond, text=units, duration=frames,
                                  lens=torch.zeros(1, dtype=torch.long, device=dev),
                                  steps=args.steps, cfg_strength=args.cfg_strength,
                                  sway_sampling_coef=-1.0, no_ref_audio=True,
                                  vocoder=None, seed=args.seed + i,
                                  use_epss=True)
            wav = vocoder(mel.permute(0, 2, 1).contiguous()).squeeze().float().cpu()
        wav = (wav / wav.abs().max().clamp_min(1e-4) * 0.95).clamp(-1, 1)
        tag = f"{i:02d}_{Path(r['src']).stem}"
        sf.write(out / "source" / f"{tag}.wav", source_16k(r["src"]).numpy(), SR)
        if args.reference_key:
            sf.write(out / "target" / f"{tag}.wav", source_16k(r[args.reference_key]).numpy(), SR)
        sf.write(out / "recon" / f"{tag}.wav", wav.numpy(), SR)
        meta.append({"tag": tag, "src": r["src"], "tgt": r.get("tgt"), "group": r.get("group"),
                     "text": r.get("text_norm") or r.get("text"),
                     "units": len(r["src_units"]), "frames": frames,
                     "checkpoint_step": int(ck.get("step", 0)),
                     "cfg_strength": args.cfg_strength})
        print(f"generated {i + 1}/{len(chosen)} {tag}", flush=True)
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for r in meta: f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
