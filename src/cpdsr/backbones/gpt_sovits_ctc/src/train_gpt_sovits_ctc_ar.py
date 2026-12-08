#!/usr/bin/env python3
"""CP-DSR Stage 2 on the GPT-SoVITS v2 autoregressive semantic LM."""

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
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize


PHONE_VOCAB_SIZE = 363
PHONE_CTC_BLANK = 363
PHONE_CTC_VOCAB_SIZE = 364


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [_cpdsr_json_loads(line) for line in f if line.strip()]


def load_wav(path, sr):
    wav, source_sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(1)
    if source_sr != sr:
        wav = librosa.resample(wav, orig_sr=source_sr, target_sr=sr)
    return np.asarray(wav, np.float32)


def speaker_id(row):
    src = row["src"].replace("\\", "/")
    parts = src.split("/")
    if "LibriTTS" in parts:
        pos = max(i for i, part in enumerate(parts) if part == "LibriTTS")
        return "libri:" + parts[pos + 2]
    for part in parts:
        if re.fullmatch(r"(?:F|M|FC|MC)\d{2}", part):
            return "torgo:" + part
    raise ValueError(f"cannot infer speaker: {src}")


class PairDataset:
    def __init__(self, manifest):
        self.rows = load_jsonl(manifest)
        self._reindex()

    def _reindex(self):
        self.by_speaker = {}
        for index, row in enumerate(self.rows):
            self.by_speaker.setdefault(speaker_id(row), []).append(index)
            phone_ids = [int(value) for value in row.get("phone_ids", [])]
            if not phone_ids or min(phone_ids) < 0 or max(phone_ids) >= PHONE_VOCAB_SIZE:
                raise ValueError(f"invalid phone_ids at row {index}")

    def restrict_to_one_speaker(self, count):
        candidates = [indices for indices in self.by_speaker.values() if len(indices) >= count]
        if not candidates:
            raise ValueError(f"no speaker has {count} rows for overfit test")
        self.rows = [self.rows[index] for index in candidates[0][:count]]
        self._reindex()
    def prompt(self, index, seed, deterministic=False):
        row = self.rows[index]
        candidates = [
            other
            for other in self.by_speaker[speaker_id(row)]
            if self.rows[other]["src"] != row["src"]
        ]
        if not candidates:
            return None
        if deterministic:
            return self.rows[candidates[0]]
        rng = random.Random((seed + 1) * 1000003 + index)
        return self.rows[candidates[rng.randrange(len(candidates))]]


class SplitQKVLoRA(nn.Module):
    def __init__(self, out_features, in_features, rank=2, alpha=8):
        super().__init__()
        if out_features != 3 * in_features:
            raise ValueError("expected packed QKV projection")
        self.rank = int(rank)
        self.scale = float(alpha) / self.rank
        self.a = nn.Parameter(torch.empty(3, self.rank, in_features))
        self.b = nn.Parameter(torch.zeros(3, in_features, self.rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, weight):
        delta = torch.cat([self.b[i] @ self.a[i] for i in range(3)], dim=0)
        return weight + delta.to(weight.dtype) * self.scale


class LinearLoRA(nn.Module):
    def __init__(self, out_features, in_features, rank=2, alpha=8):
        super().__init__()
        self.scale = float(alpha) / int(rank)
        self.a = nn.Parameter(torch.empty(rank, in_features))
        self.b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, weight):
        return weight + (self.b @ self.a).to(weight.dtype) * self.scale


def inject_lora(t2s, rank=2, alpha=8):
    for parameter in t2s.parameters():
        parameter.requires_grad = False
    for layer in t2s.h.layers:
        attention = layer.self_attn
        parametrize.register_parametrization(
            attention,
            "in_proj_weight",
            SplitQKVLoRA(*attention.in_proj_weight.shape, rank, alpha).to(
                device=attention.in_proj_weight.device,
                dtype=attention.in_proj_weight.dtype,
            ),
        )
        attention.parametrizations.in_proj_weight.original.requires_grad = False
        parametrize.register_parametrization(
            attention.out_proj,
            "weight",
            LinearLoRA(*attention.out_proj.weight.shape, rank, alpha).to(
                device=attention.out_proj.weight.device,
                dtype=attention.out_proj.weight.dtype,
            ),
        )
        attention.out_proj.parametrizations.weight.original.requires_grad = False


def trainable_state_dict(module):
    return {
        name: parameter.detach().cpu()
        for name, parameter in module.named_parameters()
        if parameter.requires_grad
    }


class SemanticCache:
    def __init__(self, model, ssl_model, cache_dir, device):
        self.model = model
        self.ssl_model = ssl_model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.entries = sum(1 for _ in self.cache_dir.glob("*.pt"))

    @torch.no_grad()
    def get(self, path):
        key = hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()
        cache = self.cache_dir / f"{key}.pt"
        if cache.exists():
            return _cpdsr_checkpoint_load(cache, map_location="cpu")["semantic"].long()
        from feature_extractor import cnhubert

        wav = torch.from_numpy(load_wav(path, 16000)).to(self.device)
        ssl = cnhubert.get_content(self.ssl_model, wav)
        codes = self.model.extract_latent(ssl)[0, 0].long().cpu()
        temp = cache.with_suffix(f".{os.getpid()}.{time.time_ns()}.tmp")
        torch.save({"path": path, "semantic": codes}, temp)
        if cache.exists():
            temp.unlink()
        else:
            os.replace(temp, cache)
        self.entries += 1
        return codes


class GenCTCHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, PHONE_CTC_VOCAB_SIZE)

    def forward(self, hidden):
        return self.proj(hidden)


def build_condition(rows, frontend, audio_encoder, adapter, device, blank):
    from train_prefix import compress_batch, encode_feats_ctc_probs

    audios = [load_wav(row["src"], 16000) for row in rows]
    with torch.no_grad():
        features, ctc_arg, valid, pblank = encode_feats_ctc_probs(
            frontend, audios, device
        )
        compressed = compress_batch(
            features, ctc_arg, valid, blank, "frame_average", pblank=pblank
        )
    encoded = audio_encoder.encode_list(compressed, device)
    encoded = encoded[0] if isinstance(encoded, tuple) else encoded
    return [adapter(item) for item in encoded], valid


def make_ar_inputs(t2s, condition, semantics):
    """Official GPT-SoVITS attention pattern with external continuous text input."""
    x = t2s.ar_text_position(condition.unsqueeze(0))
    semantic = semantics.unsqueeze(0).long()
    eos = int(t2s.EOS)
    y_input = semantic
    targets = F.pad(semantic, (0, 1), value=eos)
    y_position = t2s.ar_audio_position(t2s.ar_audio_embedding(y_input))
    x_len = x.shape[1]
    y_len = y_input.shape[1]
    x_mask = F.pad(
        torch.zeros((x_len, x_len), dtype=torch.bool, device=x.device),
        (0, y_len),
        value=True,
    )
    y_mask = F.pad(
        torch.triu(
            torch.ones((y_len, y_len), dtype=torch.bool, device=x.device),
            diagonal=1,
        ),
        (x_len, 0),
        value=False,
    )
    attention_mask = torch.cat([x_mask, y_mask], 0)
    hidden, _ = t2s.h((torch.cat([x, y_position], 1), None), mask=attention_mask)
    prediction_hidden = hidden[:, x_len - 1 :]
    logits = t2s.ar_predict_layer(prediction_hidden)
    return logits, targets, prediction_hidden


def losses_for_pair(t2s, gen_ctc, condition, prompt_sem, target_sem, phone_ids):
    combined = torch.cat([prompt_sem, target_sem]).to(condition.device)
    logits, targets, hidden = make_ar_inputs(t2s, condition, combined)
    prompt_len = int(prompt_sem.numel())
    target_len = int(target_sem.numel())
    selected_logits = logits[:, prompt_len : prompt_len + target_len + 1]
    selected_targets = targets[:, prompt_len : prompt_len + target_len + 1]
    speech_loss = F.cross_entropy(
        selected_logits.reshape(-1, selected_logits.shape[-1]),
        selected_targets.reshape(-1),
    )
    with torch.no_grad():
        speech_acc = float(
            (selected_logits.argmax(-1) == selected_targets).float().mean().item()
        )

    target_hidden = hidden[:, prompt_len : prompt_len + target_len]
    ctc_logits = gen_ctc(target_hidden).log_softmax(-1).transpose(0, 1)
    labels = torch.tensor(phone_ids, dtype=torch.long, device=condition.device)
    gen_ctc_loss = F.ctc_loss(
        ctc_logits,
        labels,
        torch.tensor([target_len], device=condition.device),
        torch.tensor([labels.numel()], device=condition.device),
        blank=PHONE_CTC_BLANK,
        zero_infinity=True,
    )
    return speech_loss, speech_acc, gen_ctc_loss


@torch.no_grad()
def validate(
    t2s,
    gen_ctc,
    dataset,
    semantic_cache,
    build_condition_kwargs,
    rows,
    seed,
    prompt_mode,
):
    t2s.eval()
    gen_ctc.eval()
    audio_encoder = build_condition_kwargs["audio_encoder"]
    adapter = build_condition_kwargs["adapter"]
    audio_encoder.eval()
    adapter.eval()
    total_loss = total_ctc = total_acc = 0.0
    for index in range(min(rows, len(dataset.rows))):
        target = dataset.rows[index]
        prompt = (
            dataset.prompt(index, seed, deterministic=True)
            if prompt_mode == "paired"
            else None
        )
        input_rows = [target] if prompt is None else [prompt, target]
        conditions, _ = build_condition(
            input_rows, **build_condition_kwargs
        )
        condition = torch.cat(conditions, 0)
        prompt_sem = (
            torch.empty(0, dtype=torch.long, device=condition.device)
            if prompt is None
            else semantic_cache.get(prompt["tgt"]).to(condition.device)
        )
        target_sem = semantic_cache.get(target["tgt"]).to(condition.device)
        loss, acc, ctc = losses_for_pair(
            t2s, gen_ctc, condition, prompt_sem, target_sem, target["phone_ids"]
        )
        total_loss += float(loss.item())
        total_ctc += float(ctc.item())
        total_acc += acc
    count = min(rows, len(dataset.rows))
    t2s.train()
    gen_ctc.train()
    audio_encoder.train()
    adapter.train()
    return total_loss / count, total_acc / count, total_ctc / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpdsr_root", required=True)
    parser.add_argument("--gpt_sovits", required=True)
    parser.add_argument("--gpt_ckpt", required=True)
    parser.add_argument("--sovits_ckpt", required=True)
    parser.add_argument("--hubert", required=True)
    parser.add_argument("--frontend_ckpt", required=True)
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)
    parser.add_argument("--semantic_cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr_audio", type=float, default=2e-4)
    parser.add_argument("--lr_lora", type=float, default=2e-4)
    parser.add_argument("--lr_t2s", type=float, default=None)
    parser.add_argument("--lr_gctc", type=float, default=1e-3)
    parser.add_argument("--gen_ctc_weight", type=float, default=0.3)
    parser.add_argument("--gen_ctc_ramp_steps", type=int, default=1000)
    parser.add_argument("--lora_r", type=int, default=2)
    parser.add_argument("--lora_alpha", type=int, default=8)
    parser.add_argument(
        "--t2s_tuning", choices=("lora", "full"), default="lora"
    )
    parser.add_argument(
        "--prompt_mode",
        choices=("paired", "none"),
        default="paired",
        help="Use a same-speaker semantic prefix or train target-only from BOS.",
    )
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--val_rows", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit_rows", type=int, default=0)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    sys.path[:0] = [
        os.path.join(args.cpdsr_root, "core"),
        os.path.join(args.cpdsr_root, "stage2_prefix"),
        args.gpt_sovits,
        os.path.join(args.gpt_sovits, "GPT_SoVITS"),
    ]
    from AR.models.t2s_model import Text2SemanticDecoder
    import AR.modules.patched_mha_with_cache as patched_mha
    from cosy_core import Wav2VecFrontend
    from feature_extractor import cnhubert
    from module.models import SynthesizerTrn
    from train_prefix import AudioEncoder

    # GPT-SoVITS globally patches torch MHA. Its torch-2.1 compatibility file
    # imports the packed private projection but omits the separate-QKV helper
    # used by WavLM. Restore that helper without changing either model's math.
    patched_mha._in_projection = F._in_projection

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    train_data = PairDataset(args.train_manifest)
    val_data = PairDataset(args.val_manifest)
    if args.overfit_rows:
        train_data.restrict_to_one_speaker(args.overfit_rows)
        val_data = train_data
    print(
        f"[data] train={len(train_data.rows)} val={len(val_data.rows)} "
        f"stage1={args.frontend_ckpt}",
        flush=True,
    )

    frontend = Wav2VecFrontend(args.frontend_ckpt, device, unfreeze_top=0).eval()
    for parameter in frontend.parameters():
        parameter.requires_grad = False
    blank = int(frontend.model.config.pad_token_id)
    audio_encoder = AudioEncoder(out_dim=896).to(device)

    gpt_checkpoint = _cpdsr_checkpoint_load(args.gpt_ckpt, map_location="cpu", weights_only=False)
    t2s = Text2SemanticDecoder(gpt_checkpoint["config"]).to(device)
    t2s.load_state_dict(
        {
            key.removeprefix("model."): value
            for key, value in gpt_checkpoint["weight"].items()
        },
        strict=True,
    )
    if args.t2s_tuning == "lora":
        inject_lora(t2s, args.lora_r, args.lora_alpha)
    else:
        for parameter in t2s.parameters():
            parameter.requires_grad = True
    adapter = nn.Sequential(nn.Linear(896, 512), nn.LayerNorm(512)).to(device)
    gen_ctc = GenCTCHead(512).to(device)

    sovits_checkpoint = _cpdsr_checkpoint_load(
        args.sovits_ckpt, map_location="cpu", weights_only=False
    )
    hps = sovits_checkpoint["config"]
    hps["model"]["semantic_frame_rate"] = "25hz"
    hps["model"]["version"] = "v2"
    sovits = SynthesizerTrn(
        hps["data"]["filter_length"] // 2 + 1,
        hps["train"]["segment_size"] // hps["data"]["hop_length"],
        n_speakers=hps["data"]["n_speakers"],
        **hps["model"],
    ).to(device)
    sovits.load_state_dict(sovits_checkpoint["weight"], strict=False)
    sovits.eval()
    for parameter in sovits.parameters():
        parameter.requires_grad = False
    cnhubert.cnhubert_base_path = args.hubert
    ssl_model = cnhubert.get_model().eval().to(device)
    for parameter in ssl_model.parameters():
        parameter.requires_grad = False
    semantic_cache = SemanticCache(
        sovits, ssl_model, args.semantic_cache, device
    )

    trainable_t2s = [p for p in t2s.parameters() if p.requires_grad]
    groups = [
        {
            "params": list(audio_encoder.parameters()) + list(adapter.parameters()),
            "base_lr": args.lr_audio,
        },
        {
            "params": trainable_t2s,
            "base_lr": args.lr_t2s if args.lr_t2s is not None else args.lr_lora,
        },
        {"params": list(gen_ctc.parameters()), "base_lr": args.lr_gctc},
    ]
    optimizer = torch.optim.AdamW(
        groups, betas=(0.9, 0.98), weight_decay=0.01
    )
    start_step = 0
    last_path = output / "last.pt"
    if args.resume and last_path.exists():
        checkpoint = _cpdsr_checkpoint_load(last_path, map_location="cpu")
        audio_encoder.load_state_dict(checkpoint["audio_encoder"])
        adapter.load_state_dict(checkpoint["adapter"])
        gen_ctc.load_state_dict(checkpoint["gen_ctc"])
        t2s.load_state_dict(checkpoint["t2s_trainable"], strict=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        print(f"[resume] step={start_step}", flush=True)

    build_kwargs = dict(
        frontend=frontend,
        audio_encoder=audio_encoder,
        adapter=adapter,
        device=device,
        blank=blank,
    )
    print(
        f"[params] audio={sum(p.numel() for p in audio_encoder.parameters())/1e6:.2f}M "
        f"adapter={sum(p.numel() for p in adapter.parameters())/1e6:.2f}M "
        f"t2s_{args.t2s_tuning}={sum(p.numel() for p in trainable_t2s)/1e6:.3f}M "
        f"gctc={sum(p.numel() for p in gen_ctc.parameters())/1e6:.3f}M "
        f"blank={blank}",
        flush=True,
    )

    if args.smoke:
        args.steps = start_step + 4
        args.log_every = 1
        args.eval_every = 2
        args.save_every = 2
        args.val_rows = 2

    def lr_scale(step):
        if step < args.warmup:
            return max(step / max(1, args.warmup), 1e-8)
        return args.warmup**0.5 / max(step, 1) ** 0.5

    step = start_step
    micro_step = 0
    epoch = 0
    running_loss = running_ctc = running_acc = 0.0
    running_count = 0
    started = time.time()
    optimizer.zero_grad(set_to_none=True)
    while not args.steps or step < args.steps:
        epoch += 1
        indices = list(range(len(train_data.rows)))
        random.Random(args.seed + epoch).shuffle(indices)
        for index in indices:
            target = train_data.rows[index]
            prompt = (
                train_data.prompt(
                    index, args.seed + epoch * 100000 + micro_step
                )
                if args.prompt_mode == "paired"
                else None
            )
            input_rows = [target] if prompt is None else [prompt, target]
            conditions, _ = build_condition(input_rows, **build_kwargs)
            condition = torch.cat(conditions, 0)
            prompt_sem = (
                torch.empty(0, dtype=torch.long, device=device)
                if prompt is None
                else semantic_cache.get(prompt["tgt"]).to(device)
            )
            target_sem = semantic_cache.get(target["tgt"]).to(device)
            speech_loss, speech_acc, ctc_loss = losses_for_pair(
                t2s,
                gen_ctc,
                condition,
                prompt_sem,
                target_sem,
                target["phone_ids"],
            )
            ramp = min(1.0, step / max(1, args.gen_ctc_ramp_steps))
            loss = speech_loss + args.gen_ctc_weight * ramp * ctc_loss
            (loss / args.grad_accum).backward()
            micro_step += 1
            running_loss += float(speech_loss.item())
            running_ctc += float(ctc_loss.item())
            running_acc += speech_acc
            running_count += 1
            if micro_step % args.grad_accum:
                continue

            step += 1
            scale = lr_scale(step)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], 1.0
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if step % args.log_every == 0:
                elapsed = max(time.time() - started, 1e-6)
                print(
                    f"step {step} speech {running_loss/running_count:.4f} "
                    f"acc {running_acc/running_count:.4f} "
                    f"gen_ctc {running_ctc/running_count:.4f} "
                    f"gnorm {float(grad_norm):.3f} {args.log_every/elapsed:.3f} it/s "
                    f"cache={semantic_cache.entries}",
                    flush=True,
                )
                running_loss = running_ctc = running_acc = 0.0
                running_count = 0
                started = time.time()

            save_now = step % args.save_every == 0 or step == args.steps
            eval_now = step % args.eval_every == 0
            if save_now or eval_now:
                state = {
                    "step": step,
                    "args": vars(args),
                    "audio_encoder": audio_encoder.state_dict(),
                    "adapter": adapter.state_dict(),
                    "t2s_trainable": trainable_state_dict(t2s),
                    "gen_ctc": gen_ctc.state_dict(),
                    "optimizer": optimizer.state_dict(),
                }
                torch.save(state, last_path)
                if save_now:
                    torch.save(
                        {key: value for key, value in state.items() if key != "optimizer"},
                        output / f"step_{step}.pt",
                    )
            if eval_now:
                val_loss, val_acc, val_ctc = validate(
                    t2s,
                    gen_ctc,
                    val_data,
                    semantic_cache,
                    build_kwargs,
                    args.val_rows,
                    args.seed,
                    args.prompt_mode,
                )
                print(
                    f"[valid] step {step} loss {val_loss:.4f} acc {val_acc:.4f} "
                    f"gen_ctc {val_ctc:.4f}",
                    flush=True,
                )
            if args.steps and step >= args.steps:
                break

    with open(output / "STAGE2_COMPLETE.json", "w", encoding="utf-8") as handle:
        json.dump({"step": step}, handle, indent=2)
    print(f"[done] step={step}", flush=True)


if __name__ == "__main__":
    main()
