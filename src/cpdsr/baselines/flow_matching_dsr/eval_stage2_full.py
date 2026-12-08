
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

import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF

CODE = Path(__file__).resolve().parent
CPDSR_ROOT = CODE.parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CPDSR_ROOT / "external" / "F5-TTS" / "src"))
sys.path.insert(0, str(CPDSR_ROOT / "external" / "BigVGAN"))

import bigvgan
from f5_tts.model.modules import MelSpec
from sample_stage1 import HOP, N_FFT, N_MELS, SR, VOCAB, WIN, duration_frames, make_model


def load_wav(path):
    wav, sample_rate = torchaudio.load(path)
    wav = wav.float().mean(0)
    if sample_rate != SR:
        wav = AF.resample(wav, sample_rate, SR)
    return (wav / wav.abs().max().clamp_min(1e-4)).clamp(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bigvgan", required=True)
    ap.add_argument("--shard_id", type=int, required=True)
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--expected_rows", type=int, default=361)
    ap.add_argument("--cfg_strength", type=float, default=2.0)
    ap.add_argument("--duration_key", choices=["src", "tgt"], default="tgt")
    ap.add_argument("--no_epss", action="store_true")
    ap.add_argument("--prompt_manifest", default="")
    ap.add_argument("--prompt_map_manifest", default="")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    if args.prompt_manifest and args.prompt_map_manifest:
        raise ValueError("--prompt_manifest and --prompt_map_manifest are mutually exclusive")

    device = torch.device("cuda:0")
    checkpoint = _cpdsr_checkpoint_load(args.ckpt, map_location="cpu")
    model = make_model().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    vocoder = bigvgan.BigVGAN.from_pretrained(
        args.bigvgan, use_cuda_kernel=False
    ).to(device)
    vocoder.remove_weight_norm()
    vocoder.eval()

    with open(args.units, encoding="utf-8") as handle:
        rows = [_cpdsr_json_loads(line) for line in handle if line.strip()]
    rows = [r for r in rows if not r.get("error") and r.get("src_units")]
    if args.expected_rows:
        assert len(rows) == args.expected_rows, len(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompt = None
    prompt_mel = None
    prompt_frames = 0
    prompt_map = {}
    prompt_mel_cache = {}
    mel_fn = None
    if args.prompt_manifest:
        with open(args.prompt_manifest, encoding="utf-8") as handle:
            prompt_rows = [_cpdsr_json_loads(line) for line in handle if line.strip()]
        assert len(prompt_rows) == 1 and prompt_rows[0].get("src_units")
        prompt = prompt_rows[0]
        mel_fn = MelSpec(
            n_fft=N_FFT,
            hop_length=HOP,
            win_length=WIN,
            n_mel_channels=N_MELS,
            target_sample_rate=SR,
            mel_spec_type="bigvgan",
        ).to(device)
        with torch.inference_mode():
            prompt_mel = mel_fn(load_wav(prompt["tgt"]).to(device).unsqueeze(0))
            prompt_mel = prompt_mel.permute(0, 2, 1).contiguous()
        prompt_frames = prompt_mel.shape[1]
    elif args.prompt_map_manifest:
        with open(args.prompt_map_manifest, encoding="utf-8") as handle:
            prompt_rows = [_cpdsr_json_loads(line) for line in handle if line.strip()]
        prompt_map = {row["query_src"]: row for row in prompt_rows}
        assert len(prompt_map) == len(rows), (len(prompt_map), len(rows))
        assert all(row["src"] in prompt_map for row in rows)
        mel_fn = MelSpec(
            n_fft=N_FFT,
            hop_length=HOP,
            win_length=WIN,
            n_mel_channels=N_MELS,
            target_sample_rate=SR,
            mel_spec_type="bigvgan",
        ).to(device)
    metadata = []
    selected = [(i, r) for i, r in enumerate(rows) if i % args.num_shards == args.shard_id]
    for done, (index, row) in enumerate(selected, 1):
        tag = f"{index:04d}_{Path(row['src']).stem}"
        wav_path = out / f"{tag}_full.wav"
        frames = duration_frames(row[args.duration_key])
        row_prompt = prompt
        row_prompt_mel = prompt_mel
        row_prompt_frames = prompt_frames
        if prompt_map:
            mapped = prompt_map[row["src"]]
            row_prompt = {
                "src": mapped["prompt_src"],
                "tgt": mapped["prompt_tgt"],
                "src_units": mapped["prompt_units"],
            }
            cache_key = mapped["prompt_tgt"]
            if cache_key not in prompt_mel_cache:
                with torch.inference_mode():
                    cached = mel_fn(load_wav(cache_key).to(device).unsqueeze(0))
                    cached = cached.permute(0, 2, 1).contiguous()
                prompt_mel_cache[cache_key] = cached
            row_prompt_mel = prompt_mel_cache[cache_key]
            row_prompt_frames = row_prompt_mel.shape[1]
        if not wav_path.is_file():
            unit_values = row["src_units"]
            if row_prompt is not None:
                unit_values = row_prompt["src_units"] + unit_values
            units = torch.tensor(
                [unit_values], dtype=torch.long, device=device
            ).clamp(0, VOCAB - 1)
            if row_prompt_mel is None:
                condition = torch.zeros(1, frames, N_MELS, device=device)
                total_frames = frames
                condition_lens = torch.zeros(1, dtype=torch.long, device=device)
            else:
                condition = row_prompt_mel
                total_frames = row_prompt_frames + frames
                condition_lens = torch.tensor([row_prompt_frames], dtype=torch.long, device=device)
            with torch.inference_mode():
                mel, _ = model.sample(
                    cond=condition,
                    text=units,
                    duration=total_frames,
                    lens=condition_lens,
                    steps=args.steps,
                    cfg_strength=args.cfg_strength,
                    sway_sampling_coef=-1.0,
                    no_ref_audio=row_prompt is None,
                    vocoder=None,
                    seed=args.seed + index,
                    use_epss=not args.no_epss,
                )
                if row_prompt is not None:
                    mel = mel[:, row_prompt_frames : row_prompt_frames + frames]
                wav = vocoder(mel.permute(0, 2, 1).contiguous()).squeeze().float().cpu()
            wav = (wav / wav.abs().max().clamp_min(1e-4) * 0.95).clamp(-1, 1)
            temp_path = out / f".{tag}.tmp.wav"
            sf.write(temp_path, wav.numpy(), 16000)
            os.replace(temp_path, wav_path)
        metadata.append(
            {
                "index": index,
                "tag": tag,
                "group": row.get("group"),
                "ref": row.get("text_norm") or row.get("text") or "",
                "src": row["src"],
                "tgt": row["tgt"],
                "duration_mode": (
                    "source_audio" if args.duration_key == "src" else "gt_piper_target"
                ),
                "target_frames": frames,
                "checkpoint_step": int(checkpoint.get("step", 0)),
                "cfg_strength": args.cfg_strength,
                "use_epss": not args.no_epss,
                "prompt_src": row_prompt.get("src") if row_prompt else None,
                "prompt_tgt": row_prompt.get("tgt") if row_prompt else None,
                "prompt_frames": row_prompt_frames,
            }
        )
        if done % 10 == 0 or done == len(selected):
            print(f"shard={args.shard_id} generated={done}/{len(selected)}", flush=True)

    meta_path = out / f"metadata_shard{args.shard_id:02d}.jsonl"
    with open(meta_path, "w", encoding="utf-8") as handle:
        for row in metadata:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
