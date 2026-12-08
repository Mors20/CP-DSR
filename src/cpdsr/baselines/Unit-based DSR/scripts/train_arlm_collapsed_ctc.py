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
from pathlib import Path

import torch
import torch.distributed as dist
from hyperpyyaml import load_hyperpyyaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler


class IndexedJsonl(Dataset):
    def __init__(self, path):
        self.path = str(path)
        self.offsets = []
        with open(self.path, "rb") as source:
            while True:
                offset = source.tell()
                line = source.readline()
                if not line:
                    break
                self.offsets.append(offset)
        self._source = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        if self._source is None:
            self._source = open(self.path, "rb")
        self._source.seek(self.offsets[index])
        return _cpdsr_json_loads(self._source.readline())

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_source"] = None
        return state


class BalancedPairs(Dataset):
    def __init__(self, torgo_path, libri_path, seed):
        self.torgo = IndexedJsonl(torgo_path)
        self.libri = IndexedJsonl(libri_path)
        if len(self.libri) < len(self.torgo):
            raise ValueError("Libri replay pool is smaller than TORGO")
        self.seed = seed
        self.libri_indices = []
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.libri_indices = random.Random(self.seed + epoch).sample(range(len(self.libri)), len(self.torgo))

    def __len__(self):
        return 2 * len(self.torgo)

    def __getitem__(self, index):
        pair_index = index // 2
        if index % 2 == 0:
            return self.torgo[pair_index]
        return self.libri[self.libri_indices[pair_index]]


def collate(rows):
    src = [torch.tensor(row["src_token"], dtype=torch.long) for row in rows]
    tgt = [torch.tensor(row["tgt_token"], dtype=torch.long) for row in rows]
    phones = [torch.tensor(row["phone_token"], dtype=torch.long) for row in rows]
    return {
        "src_token": torch.nn.utils.rnn.pad_sequence(src, batch_first=True, padding_value=0),
        "src_token_len": torch.tensor([item.numel() for item in src]),
        "tgt_token": torch.nn.utils.rnn.pad_sequence(tgt, batch_first=True, padding_value=0),
        "tgt_token_len": torch.tensor([item.numel() for item in tgt]),
        "phone_token": torch.nn.utils.rnn.pad_sequence(phones, batch_first=True, padding_value=0),
        "phone_token_len": torch.tensor([item.numel() for item in phones]),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--torgo-cache", required=True)
    parser.add_argument("--libri-cache", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--phone-vocab-size", type=int, default=41)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--ctc-start", type=float, default=0.1)
    parser.add_argument("--ctc-end", type=float, default=0.5)
    parser.add_argument("--ctc-ramp-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--resume")
    return _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)


def ctc_weight(args, step):
    progress = min(1.0, step / max(1, args.ctc_ramp_steps))
    return args.ctc_start + progress * (args.ctc_end - args.ctc_start)


def cpu_state_dict(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def main():
    args = parse_args()
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world = dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    seed = 20260801
    random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    with open(args.config, encoding="utf-8") as source:
        cfg = load_hyperpyyaml(source)
    model = cfg["lm"]
    official_state = _cpdsr_checkpoint_load(args.checkpoint, map_location="cpu")
    official_state.pop("epoch", None)
    official_state.pop("step", None)
    model.load_state_dict(official_state, strict=True)
    original_ctc = {key: value.clone() for key, value in official_state.items() if key.startswith("ctc_proj.")}
    model.ctc_proj = nn.Linear(model.token_encoder.output_size(), args.phone_vocab_size)
    model.ctc_vocab_size = args.phone_vocab_size
    model.ctc_target_key = "phone_token"
    model.ctc_loss_weight = args.ctc_start
    model = DDP(model.to(device), device_ids=[local_rank], find_unused_parameters=False)

    dataset = BalancedPairs(args.torgo_cache, args.libri_cache, seed)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collate,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=False,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    updates_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = updates_per_epoch * args.epochs
    global_step = 0
    start_epoch = 0
    if args.resume:
        resume = _cpdsr_checkpoint_load(args.resume, map_location="cpu")
        model.module.load_state_dict(resume["model"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        global_step = resume["step"]
        start_epoch = resume["epoch"]

    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"torgo={len(dataset.torgo)} libri_pool={len(dataset.libri)} balanced_epoch={len(dataset)} "
            f"world={world} effective_batch={world * args.batch_size * args.grad_accum} "
            f"updates_per_epoch={updates_per_epoch} total_steps={total_steps}",
            flush=True,
        )

    def save_checkpoint(name, epoch):
        training_state = cpu_state_dict(model.module)
        payload = {
            "model": training_state,
            "optimizer": optimizer.state_dict(),
            "step": global_step,
            "epoch": epoch,
            "phone_vocab_size": args.phone_vocab_size,
        }
        torch.save(payload, output_dir / name)
        inference_state = dict(training_state)
        inference_state.update(original_ctc)
        torch.save(inference_state, output_dir / name.replace(".pt", ".inference.pt"))
        if name == "last.pt":
            tmp = output_dir / "final_model.pt.tmp"
            torch.save(inference_state, tmp)
            tmp.replace(output_dir / "final_model.pt")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    from itertools import count
    for epoch in count(start_epoch):
        if args.epochs and epoch >= args.epochs:
            break
        dataset.set_epoch(epoch)
        sampler.set_epoch(epoch)
        for micro_step, batch in enumerate(loader):
            sync = (micro_step + 1) % args.grad_accum == 0 or micro_step + 1 == len(loader)
            model.module.ctc_loss_weight = ctc_weight(args, global_step)
            context = torch.enable_grad() if sync else model.no_sync()
            with context:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    metrics = model(batch, device)
                    loss = metrics["loss"] / args.grad_accum
                loss.backward()
            if not sync:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            global_step += 1
            if global_step <= args.warmup_steps:
                scale = global_step / args.warmup_steps
            elif not args.epochs:
                scale = 1.0
            else:
                progress = (global_step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
                scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if rank == 0 and global_step % args.log_steps == 0:
                print(
                    f"epoch={epoch} step={global_step}/{total_steps} loss={metrics['loss'].item():.5f} "
                    f"ce={metrics['ce_loss'].item():.5f} ctc={metrics['ctc_loss'].item():.5f} "
                    f"ctc_w={model.module.ctc_loss_weight:.3f} acc={metrics['acc'].item():.5f} "
                    f"lr={optimizer.param_groups[0]['lr']:.3e}",
                    flush=True,
                )
            if rank == 0 and global_step % args.save_steps == 0:
                save_checkpoint(f"step_{global_step}.pt", epoch)
                save_checkpoint("last.pt", epoch)
        if rank == 0:
            save_checkpoint("last.pt", epoch + 1)

    if rank == 0:
        final_state = cpu_state_dict(model.module)
        final_state.update(original_ctc)
        torch.save(final_state, output_dir / "final_model.pt")
        print(f"training_complete step={global_step}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
