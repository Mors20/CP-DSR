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
import math
import os
import random
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
import whisper
from peft import LoraConfig, inject_adapter_in_model
from torch.utils.data import DataLoader, Dataset
from whisper.tokenizer import get_tokenizer


PUNCT = re.compile(r"[^a-z0-9' ]+")
WS = re.compile(r"\s+")


def norm(text):
    text = str(text or "").lower().replace("-", " ")
    return WS.sub(" ", PUNCT.sub(" ", text)).strip()


def load_audio(path, sample_rate=16000):
    audio, got_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(audio).mean(dim=1)
    if got_rate != sample_rate:
        waveform = AF.resample(waveform, got_rate, sample_rate)
    return waveform.numpy()


class ManifestDataset(Dataset):
    def __init__(self, path):
        self.rows = []
        for line in open(path, encoding="utf-8"):
            row = _cpdsr_json_loads(line)
            # text_norm in this manifest merges punctuation-separated words
            # (for example, "No-no" -> "NONO"). Normalize the raw transcript.
            text = norm(row.get("text") or row.get("text_norm"))
            if text:
                self.rows.append({"src": row["src"], "text": text})

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def adapter_state(model):
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if "lora_" in key
    }


def save_adapter(model, output_dir, config, update, optimizer=None, scaler=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"update": update, "adapter_state": adapter_state(model)}
    torch.save(payload, output_dir / "adapter.pt")
    with open(output_dir / "adapter_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "r": config.r,
                "lora_alpha": config.lora_alpha,
                "lora_dropout": config.lora_dropout,
                "target_modules": sorted(config.target_modules),
                "update": update,
                "label_padding": -100,
                "eot_supervised": True,
            },
            handle,
            indent=2,
        )
    if optimizer is not None:
        torch.save(
            {
                "update": update,
                "adapter_state": payload["adapter_state"],
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler else None,
            },
            output_dir.parent / "state_last.pt",
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_manifest", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--model", default="medium")
    ap.add_argument(
        "--download_root",
        default=_cpdsr_path('hf_cache/xdg/whisper'),
    )
    ap.add_argument("--updates", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    ap.add_argument("--warmup_updates", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=250)
    ap.add_argument("--recovery_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260801)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(args.model, download_root=args.download_root, device=device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["query", "value"],
        lora_dropout=0.05,
        bias="none",
    )
    model = inject_adapter_in_model(config, model, adapter_name="default")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable_parameters={trainable}", flush=True)

    tokenizer = get_tokenizer(
        multilingual=model.is_multilingual,
        language="en",
        task="transcribe",
    )
    dataset = ManifestDataset(args.train_manifest)
    generator = torch.Generator().manual_seed(args.seed)

    def collate(batch):
        mels, sequences = [], []
        for row in batch:
            audio = whisper.pad_or_trim(load_audio(row["src"]))
            mels.append(whisper.log_mel_spectrogram(audio))
            sequence = (
                list(tokenizer.sot_sequence_including_notimestamps)
                + tokenizer.encode(row["text"])
                + [tokenizer.eot]
            )
            sequences.append(torch.tensor(sequence, dtype=torch.long))
        max_length = max(sequence.numel() for sequence in sequences)
        decoder_input = torch.full(
            (len(sequences), max_length - 1),
            tokenizer.eot,
            dtype=torch.long,
        )
        labels = torch.full(
            (len(sequences), max_length - 1),
            -100,
            dtype=torch.long,
        )
        for index, sequence in enumerate(sequences):
            decoder_input[index, : sequence.numel() - 1] = sequence[:-1]
            labels[index, : sequence.numel() - 1] = sequence[1:]
        return (
            torch.stack(mels).to(device),
            decoder_input.to(device),
            labels.to(device),
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=collate,
        drop_last=True,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    update = 0
    state_path = output_dir / "state_last.pt"
    if state_path.exists():
        state = _cpdsr_checkpoint_load(state_path, map_location="cpu")
        model.load_state_dict(state["adapter_state"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        update = int(state["update"])
        print(f"resumed_update={update}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    losses = []
    while not args.updates or update < args.updates:
        for mel, decoder_input, labels in loader:
            with torch.cuda.amp.autocast(enabled=device == "cuda"):
                logits = model(mel, decoder_input)
                raw_loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=-100,
                )
                loss = raw_loss / args.grad_accum
            scaler.scale(loss).backward()
            losses.append(float(raw_loss.detach()))
            micro_step += 1
            if micro_step % args.grad_accum:
                continue
            update += 1
            scale = min(1.0, update / max(1, args.warmup_updates))
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate * scale
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if update % 10 == 0:
                mean_loss = sum(losses[-10 * args.grad_accum :]) / min(
                    len(losses), 10 * args.grad_accum
                )
                print(
                    f"update={update}/{args.updates} loss={mean_loss:.5f} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e}",
                    flush=True,
                )
            if update % args.recovery_every == 0:
                save_adapter(
                    model,
                    output_dir / "last",
                    config,
                    update,
                    optimizer,
                    scaler,
                )
            if update % args.save_every == 0:
                save_adapter(model, output_dir / f"update_{update}", config, update)
            if args.updates and update >= args.updates:
                break

    save_adapter(model, output_dir / "last", config, update, optimizer, scaler)
    (output_dir / "training.done").write_text(f"update={update}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
