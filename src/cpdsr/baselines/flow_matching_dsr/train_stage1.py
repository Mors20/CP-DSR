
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
import torch.distributed as dist
import torch.nn as nn
import torchaudio
import torchaudio.functional as AF
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

CPDSR_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CPDSR_ROOT / "external" / "F5-TTS" / "src"))
from f5_tts.model.backbones.dit import DiT
from f5_tts.model.cfm import CFM
from f5_tts.model.modules import MelSpec

SR, HOP, WIN, N_FFT, N_MELS, VOCAB = 16000, 160, 640, 1024, 80, 512


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [_cpdsr_json_loads(x) for x in f if x.strip()]


def load_wav(path):
    wav, sr = torchaudio.load(path)
    wav = wav.float().mean(0)
    if sr != SR:
        wav = AF.resample(wav, sr, SR)
    return (wav / wav.abs().max().clamp_min(1e-4)).clamp(-1, 1)


class UnitsMelDataset(Dataset):
    def __init__(self, path, max_frames, target_key="src", include_torgo=False):
        self.mel = MelSpec(n_fft=N_FFT, hop_length=HOP, win_length=WIN,
                           n_mel_channels=N_MELS, target_sample_rate=SR,
                           mel_spec_type="bigvgan")
        self.items = []
        for r in rows(path):
            if r.get("error") or not r.get("src_units"):
                continue
            if not include_torgo and "/TORGO/" in r["src"]:
                continue
            if not r.get(target_key):
                continue
            # The official filt04 manifest already limits utterance length.
            # Avoid a full CPFS metadata scan on every DDP rank at startup.
            r = dict(r)
            r["_target_audio"] = r[target_key]
            self.items.append(r)

    def __len__(self): return len(self.items)

    def __getitem__(self, i):
        r = self.items[i]
        unit = torch.tensor(r["src_units"], dtype=torch.long).clamp(0, VOCAB - 1)
        mel = self.mel(load_wav(r["_target_audio"]).unsqueeze(0)).squeeze(0).T.contiguous()
        return mel, unit, mel.shape[0]


def collate(batch):
    return (pad_sequence([x[0] for x in batch], batch_first=True),
            pad_sequence([x[1] for x in batch], batch_first=True, padding_value=-1),
            torch.tensor([x[2] for x in batch], dtype=torch.long))


def make_model(args):
    dit = DiT(dim=512, depth=9, heads=6, dim_head=64, ff_mult=2.0,
              dropout=0.1, mel_dim=N_MELS, text_num_embeds=VOCAB,
              text_dim=512, text_mask_padding=False,
              text_embedding_average_upsampling=False, conv_layers=2,
              attn_backend="torch", attn_mask_enabled=False,
              checkpoint_activations=True)
    full_generation = args.objective == "full_generation"
    return CFM(transformer=dit, sigma=0.0,
               audio_drop_prob=1.0 if full_generation else 0.3,
               cond_drop_prob=0.2, num_channels=N_MELS,
               mel_spec_kwargs=dict(n_fft=N_FFT, hop_length=HOP,
                 win_length=WIN, n_mel_channels=N_MELS,
                 target_sample_rate=SR, mel_spec_type="bigvgan"),
               frac_lengths_mask=(1.0, 1.0) if full_generation else (0.7, 1.0))


def save(path, model, opt, scheduler, scaler, step, args):
    raw = model.module if isinstance(model, DDP) else model
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": raw.state_dict(), "opt": opt.state_dict(),
                "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                "step": step, "args": vars(args)}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--warmup_steps", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=7.5e-5)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_frames", type=int, default=1024)
    ap.add_argument("--save_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init_model", default="")
    ap.add_argument("--target_key", choices=["src", "tgt"], default="src")
    ap.add_argument("--include_torgo", action="store_true")
    ap.add_argument("--objective", choices=["infilling", "full_generation"],
                    default="infilling")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    local = int(os.environ.get("LOCAL_RANK", 0)); dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    ds = UnitsMelDataset(args.units, args.max_frames, args.target_key, args.include_torgo)
    sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=1337)
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, drop_last=True,
                    num_workers=args.num_workers, persistent_workers=True,
                    pin_memory=True, collate_fn=collate)
    model = DDP(make_model(args).to(dev), device_ids=[local])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(float(s + 1) / args.warmup_steps, 1.0))
    scaler = torch.cuda.amp.GradScaler(enabled=True); step = 0
    if args.resume and args.init_model:
        raise ValueError("--resume and --init_model are mutually exclusive")
    if args.init_model:
        ck = _cpdsr_checkpoint_load(args.init_model, map_location="cpu")
        model.module.load_state_dict(ck["model"], strict=True)
        if rank == 0:
            print(f"initialized model only from {args.init_model} source_step={ck.get('step', 'unknown')}", flush=True)
    elif args.resume and os.path.exists(args.resume):
        ck = _cpdsr_checkpoint_load(args.resume, map_location="cpu")
        model.module.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        scheduler.load_state_dict(ck["scheduler"]); scaler.load_state_dict(ck["scaler"])
        step = int(ck["step"])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if rank == 0:
        print(f"paperfaithful rows={len(ds)} target_key={args.target_key} include_torgo={args.include_torgo} "
              f"objective={args.objective} mel_mask={'100%' if args.objective == 'full_generation' else '70-100%'} "
              f"world={world} effective_batch={args.batch_size*world*args.grad_accum} resume_step={step}", flush=True)
    epoch = 0; opt.zero_grad(set_to_none=True)
    while not args.max_steps or step < args.max_steps:
        sampler.set_epoch(epoch); epoch += 1
        for micro, (mel, unit, lens) in enumerate(dl, 1):
            mel, unit, lens = mel.to(dev), unit.to(dev), lens.to(dev)
            sync = micro % args.grad_accum == 0
            ctx = __import__("contextlib").nullcontext() if sync else model.no_sync()
            with ctx, torch.cuda.amp.autocast(enabled=True):
                loss, _, _ = model(mel, unit, lens=lens)
                scaled_loss = loss / args.grad_accum
            scaler.scale(scaled_loss).backward()
            if not sync: continue
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); scheduler.step()
            step += 1
            reduced = loss.detach(); dist.all_reduce(reduced); reduced /= world
            if rank == 0 and step % args.log_every == 0:
                print(f"step={step} train_loss={reduced.item():.6f} lr={scheduler.get_last_lr()[0]:.8g}", flush=True)
            if rank == 0 and step % args.save_every == 0:
                save(f"{args.out}/ckpts/step_{step}.pt", model, opt, scheduler, scaler, step, args)
                save(f"{args.out}/ckpts/last.pt", model, opt, scheduler, scaler, step, args)
                print(f"saved step={step}", flush=True)
            if args.max_steps and step >= args.max_steps: break
    if rank == 0: save(f"{args.out}/ckpts/last.pt", model, opt, scheduler, scaler, step, args)
    dist.destroy_process_group()


if __name__ == "__main__": main()
