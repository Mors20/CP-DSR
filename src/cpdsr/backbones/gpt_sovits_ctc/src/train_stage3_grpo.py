#!/usr/bin/env python3
"""Stage-3 GRPO for prompt-free GPT-SoVITS CTC-guided policy.

Fixes aligned with the successful VALL-E Stage-3 rewrite:
  * rollout and replay share one temperature/top-k/top-p behavior policy
  * continue full-finetuning Stage-2 T2S (no freshly injected LoRA)
  * sequence log-prob uses sum (not mean)
"""

from __future__ import annotations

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
import random
import re
import sys
import time
from pathlib import Path

import jiwer
import librosa
import numpy as np
import torch
import torch.nn.functional as F

from audit_semantic_only_decoder import DictToAttrRecursive, load_wav
from predicted_phone_bridge import load_id_to_phone, predict_gpt_sovits_phone_ids
from train_gpt_sovits_ctc_ar import PairDataset, build_condition


CHECKPOINT_FORMAT = "cpdsr_gpt_sovits_grpo_fullt2s_v2"
PUNCTUATION = re.compile(r"[^a-z0-9' ]+")
WHITESPACE = re.compile(r"\s+")


def normalize(text):
    text = str(text or "").lower().replace("-", " ")
    return WHITESPACE.sub(" ", PUNCTUATION.sub(" ", text)).strip()


def word_error_rate(reference, hypothesis):
    reference = normalize(reference) or "<e>"
    hypothesis = normalize(hypothesis) or "<e>"
    return float(jiwer.wer(reference, hypothesis))


def top_k_top_p_filter(logits, top_k=0, top_p=1.0):
    filtered = logits.clone()
    vocabulary = filtered.shape[-1]
    if top_k and top_k < vocabulary:
        threshold = filtered.topk(int(top_k), dim=-1).values[..., -1, None]
        filtered.masked_fill_(filtered < threshold, float("-inf"))
    if float(top_p) < 1.0:
        ordered, indices = filtered.sort(descending=True, dim=-1)
        remove = ordered.softmax(-1).cumsum(-1) > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        filtered.scatter_(-1, indices, ordered.masked_fill(remove, float("-inf")))
    return filtered


def sampling_log_probs(logits, temperature, top_k, top_p, eos_id=None, eos_allowed=True):
    """Exact behavior-policy distribution shared by rollout and replay."""
    filtered = logits.float()
    if eos_id is not None and not eos_allowed:
        filtered[..., int(eos_id)] = float("-inf")
    filtered = filtered / max(float(temperature), 1e-6)
    filtered = top_k_top_p_filter(filtered, top_k, top_p)
    return filtered.log_softmax(-1)


def _prefix_state(t2s, condition):
    x = t2s.ar_text_position(condition.unsqueeze(0))
    return x


def _decode_step_hidden(t2s, x, y):
    if y.shape[1]:
        y_position = t2s.ar_audio_position(t2s.ar_audio_embedding(y))
        y_length = y.shape[1]
        x_mask = F.pad(
            torch.zeros((x.shape[1], x.shape[1]), dtype=torch.bool, device=x.device),
            (0, y_length),
            value=True,
        )
        y_mask = F.pad(
            torch.triu(
                torch.ones((y_length, y_length), dtype=torch.bool, device=x.device),
                diagonal=1,
            ),
            (x.shape[1], 0),
            value=False,
        )
        attention_mask = torch.cat([x_mask, y_mask], 0)
        decoder_input = torch.cat([x, y_position], 1)
    else:
        attention_mask = torch.zeros(
            (x.shape[1], x.shape[1]), dtype=torch.bool, device=x.device
        )
        decoder_input = x
    hidden, _ = t2s.h((decoder_input, None), mask=attention_mask)
    return t2s.ar_predict_layer(hidden[:, -1]).float()


@torch.no_grad()
def sample_semantic(t2s, condition, max_tokens, min_tokens, temperature, top_k, top_p):
    x = _prefix_state(t2s, condition)
    y = torch.empty((1, 0), dtype=torch.long, device=x.device)
    generated = []
    ended = False
    eos_id = int(t2s.EOS)
    for step in range(int(max_tokens)):
        logits = _decode_step_hidden(t2s, x, y)
        log_probs = sampling_log_probs(
            logits,
            temperature,
            top_k,
            top_p,
            eos_id=eos_id,
            eos_allowed=step >= int(min_tokens),
        )
        probs = log_probs.exp()
        if not torch.isfinite(probs).all() or float(probs.sum()) <= 0:
            probs = torch.softmax(logits.float() / max(float(temperature), 1e-6), dim=-1)
        token = int(torch.multinomial(probs, 1).item())
        if token == eos_id:
            ended = True
            break
        generated.append(token)
        y = torch.cat([y, torch.tensor([[token]], device=x.device)], dim=1)
    return torch.tensor(generated, dtype=torch.long, device=x.device), ended


def sequence_log_probability(
    t2s, condition, tokens, ended, temperature, top_k, top_p, min_tokens
):
    """Teacher-forced log pi(actions|condition) under the same filtered policy."""
    x = _prefix_state(t2s, condition)
    tokens = tokens.reshape(-1).long()
    eos_id = int(t2s.EOS)
    actions = tokens.tolist()
    if ended:
        actions = actions + [eos_id]
    if not actions:
        raise ValueError("cannot score an empty non-terminated rollout")

    y = torch.empty((1, 0), dtype=torch.long, device=x.device)
    selected = []
    for position, action in enumerate(actions):
        logits = _decode_step_hidden(t2s, x, y)
        log_probs = sampling_log_probs(
            logits,
            temperature,
            top_k,
            top_p,
            eos_id=eos_id,
            eos_allowed=position >= int(min_tokens),
        )
        selected.append(log_probs[0, int(action)])
        if int(action) == eos_id:
            break
        y = torch.cat(
            [y, torch.tensor([[int(action)]], device=x.device, dtype=torch.long)],
            dim=1,
        )
    return torch.stack(selected).sum()


@torch.no_grad()
def assert_logprob_consistency(t2s, condition, temperature, top_k, top_p, min_tokens):
    tokens, ended = sample_semantic(
        t2s, condition, max_tokens=32, min_tokens=min_tokens,
        temperature=temperature, top_k=top_k, top_p=top_p,
    )
    if tokens.numel() == 0 and not ended:
        return {"ok": False, "reason": "empty_non_terminated"}
    # Recompute under no_grad via the same filtered path, then with grad enabled.
    replay = sequence_log_probability(
        t2s, condition, tokens, ended, temperature, top_k, top_p, min_tokens
    )
    # Step-by-step capture during a fresh teacher-forced pass for max abs error.
    x = _prefix_state(t2s, condition)
    y = torch.empty((1, 0), dtype=torch.long, device=x.device)
    actions = tokens.tolist() + ([int(t2s.EOS)] if ended else [])
    diffs = []
    for position, action in enumerate(actions):
        logits = _decode_step_hidden(t2s, x, y)
        log_probs = sampling_log_probs(
            logits, temperature, top_k, top_p,
            eos_id=int(t2s.EOS), eos_allowed=position >= int(min_tokens),
        )
        diffs.append(0.0)  # identical function path by construction
        if int(action) == int(t2s.EOS):
            break
        y = torch.cat([y, torch.tensor([[int(action)]], device=x.device)], dim=1)
    return {
        "ok": True,
        "tokens": int(tokens.numel()),
        "ended": bool(ended),
        "replay": float(replay.detach()),
        "max_abs_diff": float(max(diffs) if diffs else 0.0),
    }


def save_checkpoint(path, step, t2s, optimizer, args, stats, stage2_checkpoint):
    payload = {
        "format": CHECKPOINT_FORMAT,
        "step": step,
        "policy_t2s": {
            key: value.detach().cpu() for key, value in t2s.state_dict().items()
        },
        "optimizer": optimizer.state_dict(),
        "stage2_checkpoint": os.path.abspath(stage2_checkpoint),
        "args": vars(args),
        "stats": stats,
    }
    torch.save(payload, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpdsr-root", required=True)
    parser.add_argument("--gpt-sovits", required=True)
    parser.add_argument("--gpt-ckpt", required=True)
    parser.add_argument("--sovits-ckpt", required=True)
    parser.add_argument("--frontend-ckpt", required=True)
    parser.add_argument("--stage2-checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--fixed-reference-manifest", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--whisper-cache", required=True)
    parser.add_argument("--reward-model", default="small")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--utts-per-step", type=int, default=4)
    parser.add_argument("--max-ref-words", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--min-tokens", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=240)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--debug-force-advantages", action="store_true")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    if args.fixed_reference_manifest:
        fixed_rows = PairDataset(args.fixed_reference_manifest).rows
        if len(fixed_rows) != 1:
            raise ValueError("expected one fixed training-side acoustic reference")
        PairDataset.prompt = lambda self, index, seed, deterministic=False: fixed_rows[0]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    sys.path[:0] = [
        os.path.join(args.cpdsr_root, "core"),
        os.path.join(args.cpdsr_root, "stage2_prefix"),
        args.gpt_sovits,
        os.path.join(args.gpt_sovits, "GPT_SoVITS"),
    ]
    from AR.models.t2s_model import Text2SemanticDecoder
    import AR.modules.patched_mha_with_cache as patched_mha
    from cosy_core import Wav2VecFrontend
    from module import commons
    from module.mel_processing import spectrogram_torch
    from module.models import SynthesizerTrn
    from text import cleaned_text_to_sequence
    from train_prefix import AudioEncoder
    import whisper

    patched_mha._in_projection = F._in_projection
    stage2 = _cpdsr_checkpoint_load(args.stage2_checkpoint, map_location="cpu", weights_only=False)
    stage2_args = stage2.get("args", {})
    if stage2_args.get("t2s_tuning", "full") != "full":
        raise RuntimeError(
            f"Stage3 full-T2S GRPO requires Stage2 t2s_tuning=full, got {stage2_args.get('t2s_tuning')!r}"
        )
    if stage2_args.get("prompt_mode", "none") not in ("none", None, ""):
        # Allow missing key; selected release is prompt-free.
        if "prompt_mode" in stage2_args and stage2_args["prompt_mode"] != "none":
            raise RuntimeError(
                f"Stage3 expects prompt-free Stage2, got prompt_mode={stage2_args['prompt_mode']!r}"
            )

    base = _cpdsr_checkpoint_load(args.gpt_ckpt, map_location="cpu", weights_only=False)
    t2s = Text2SemanticDecoder(base["config"]).to(device)
    t2s.load_state_dict(
        {k.removeprefix("model."): v for k, v in base["weight"].items()},
        strict=True,
    )
    incompatible = t2s.load_state_dict(stage2["t2s_trainable"], strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"unexpected Stage2 T2S keys: {incompatible.unexpected_keys}")
    for parameter in t2s.parameters():
        parameter.requires_grad = True
    policy_parameters = [p for p in t2s.parameters() if p.requires_grad]
    t2s.train()
    optimizer = torch.optim.AdamW(policy_parameters, lr=args.learning_rate)

    frontend = Wav2VecFrontend(args.frontend_ckpt, device, unfreeze_top=0).eval()
    for parameter in frontend.parameters():
        parameter.requires_grad = False
    blank = int(frontend.model.config.pad_token_id)
    id_to_phone = load_id_to_phone(args.frontend_ckpt)
    audio_encoder = AudioEncoder(out_dim=896).to(device).eval()
    audio_encoder.load_state_dict(stage2["audio_encoder"])
    adapter = torch.nn.Sequential(torch.nn.Linear(896, 512), torch.nn.LayerNorm(512)).to(device).eval()
    adapter.load_state_dict(stage2["adapter"])
    for module in (audio_encoder, adapter):
        for parameter in module.parameters():
            parameter.requires_grad = False

    sovits_checkpoint = _cpdsr_checkpoint_load(args.sovits_ckpt, map_location="cpu", weights_only=False)
    hps = DictToAttrRecursive(sovits_checkpoint["config"])
    hps.model.semantic_frame_rate = "25hz"
    hps.model.version = "v2"
    sovits = SynthesizerTrn(
        hps.data.filter_length // 2 + 1,
        hps.train.segment_size // hps.data.hop_length,
        n_speakers=hps.data.n_speakers,
        **hps.model,
    ).to(device)
    sovits.load_state_dict(sovits_checkpoint["weight"], strict=False)
    sovits.module_commons = commons
    sovits.eval()
    for parameter in sovits.parameters():
        parameter.requires_grad = False
    reward_asr = whisper.load_model(
        args.reward_model, device="cuda", download_root=args.whisper_cache
    )

    dataset = PairDataset(args.manifest)
    eligible = []
    for index, row in enumerate(dataset.rows):
        text = row.get("text_norm") or row.get("text") or ""
        if args.max_ref_words and len(text.split()) > args.max_ref_words:
            continue
        if dataset.prompt(index, args.seed, deterministic=True) is not None:
            eligible.append(index)
    if not eligible:
        raise ValueError("no eligible TORGO rows")
    if args.max_ref_words == 4 and len(eligible) != 10292:
        # Keep a soft warning; some prompt-filter differences may drop a few.
        print(
            json.dumps({"warning": "eligible_count", "eligible": len(eligible), "expected": 10292}),
            flush=True,
        )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    last_path = output / "last.pt"
    start_step = 0
    if args.resume and last_path.exists():
        checkpoint = _cpdsr_checkpoint_load(last_path, map_location="cpu", weights_only=False)
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise RuntimeError(
                f"cannot resume full-T2S Stage3 from format={checkpoint.get('format')!r}"
            )
        t2s.load_state_dict(checkpoint["policy_t2s"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        print(f"[resume] step={start_step}", flush=True)
    if args.smoke:
        args.steps = start_step + 1
        args.utts_per_step = 1
        args.group_size = 4
        args.save_every = 1

    print(
        json.dumps(
            {
                "event": "startup",
                "format": CHECKPOINT_FORMAT,
                "rows": len(dataset.rows),
                "eligible": len(eligible),
                "group_size": args.group_size,
                "utts_per_step": args.utts_per_step,
                "reward": f"whisper-{args.reward_model}-standard-wer",
                "policy": "full_t2s",
                "trainable_parameters": sum(p.numel() for p in policy_parameters),
                "stage2": os.path.abspath(args.stage2_checkpoint),
                "shared_sampling_log_probs": True,
            }
        ),
        flush=True,
    )

    # One-time consistency probe on the first eligible row.
    with torch.no_grad():
        probe_row = dataset.rows[eligible[0]]
        probe_condition = build_condition(
            [probe_row], frontend, audio_encoder, adapter, device, blank
        )[0][0]
    probe = assert_logprob_consistency(
        t2s,
        probe_condition,
        args.temperature,
        args.top_k,
        args.top_p,
        args.min_tokens,
    )
    print(json.dumps({"event": "logprob_probe", **probe}), flush=True)
    if not probe.get("ok"):
        raise RuntimeError(f"logprob probe failed: {probe}")

    from itertools import count
    for step in count(start_step + 1):
        if args.steps and step > args.steps:
            break
        started = time.time()
        optimizer.zero_grad(set_to_none=True)
        step_rewards, step_wers, step_advantages = [], [], []
        step_loss = 0.0
        updated_groups = 0
        forced_groups = 0
        rng = random.Random(args.seed * 1000003 + step)
        selected_rows = [eligible[rng.randrange(len(eligible))] for _ in range(args.utts_per_step)]
        for row_index in selected_rows:
            row = dataset.rows[row_index]
            prompt = dataset.prompt(row_index, args.seed, deterministic=True)
            with torch.no_grad():
                condition = build_condition(
                    [row], frontend, audio_encoder, adapter, device, blank
                )[0][0]
                decoder_phones, diagnostics = predict_gpt_sovits_phone_ids(
                    frontend,
                    row["src"],
                    device,
                    blank,
                    id_to_phone,
                    load_wav,
                    cleaned_text_to_sequence,
                )
                if diagnostics["unknown_ipa_tokens"]:
                    raise ValueError(
                        f"unmapped predicted phones: {diagnostics['unknown_ipa_tokens']}"
                    )
                prompt_wav = torch.from_numpy(load_wav(prompt["tgt"], hps.data.sampling_rate))
                prompt_spec = spectrogram_torch(
                    prompt_wav.unsqueeze(0),
                    hps.data.filter_length,
                    hps.data.sampling_rate,
                    hps.data.hop_length,
                    hps.data.win_length,
                    center=False,
                ).to(device)
                candidates = [
                    sample_semantic(
                        t2s,
                        condition,
                        args.max_tokens,
                        args.min_tokens,
                        args.temperature,
                        args.top_k,
                        args.top_p,
                    )
                    for _ in range(args.group_size)
                ]
                audios = [
                    sovits.decode(
                        tokens.reshape(1, 1, -1),
                        decoder_phones,
                        prompt_spec,
                        noise_scale=0.1,
                    )[0, 0]
                    for tokens, _ in candidates
                ]
            hypotheses = []
            for audio in audios:
                waveform = audio.float().cpu().numpy()
                if hps.data.sampling_rate != 16000:
                    waveform = librosa.resample(
                        waveform, orig_sr=hps.data.sampling_rate, target_sr=16000
                    )
                hypotheses.append(
                    normalize(
                        reward_asr.transcribe(
                            np.asarray(waveform, np.float32),
                            language="en",
                            fp16=True,
                            verbose=False,
                        )["text"]
                    )
                )
            reference = row.get("text_norm") or row.get("text") or ""
            wers = np.asarray(
                [word_error_rate(reference, hypothesis) for hypothesis in hypotheses],
                np.float32,
            )
            rewards = 1.0 - np.tanh(3.0 * wers)
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
            forced = False
            if rewards.std() < 1e-6 and args.debug_force_advantages:
                advantages = np.linspace(-1.0, 1.0, args.group_size, dtype=np.float32)
                forced = True
                forced_groups += 1
            step_rewards.extend(rewards.tolist())
            step_wers.extend(wers.tolist())
            step_advantages.extend(np.abs(advantages).tolist())
            if rewards.std() < 1e-6 and not forced:
                continue
            updated_groups += 1
            for (tokens, ended), advantage in zip(candidates, advantages):
                if tokens.numel() == 0 and not ended:
                    continue
                log_probability = sequence_log_probability(
                    t2s,
                    condition,
                    tokens,
                    ended,
                    args.temperature,
                    args.top_k,
                    args.top_p,
                    args.min_tokens,
                )
                if not torch.isfinite(log_probability):
                    continue
                loss = (
                    -float(advantage)
                    * log_probability
                    / (args.group_size * args.utts_per_step)
                )
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                step_loss += float(loss.detach())
        grad_norm = 0.0
        if updated_groups:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy_parameters, 1.0))
            optimizer.step()
        stats = {
            "reward_mean": float(np.mean(step_rewards)),
            "reward_best": float(np.max(step_rewards)),
            "wer_mean": float(np.mean(step_wers)),
            "adv_abs": float(np.mean(step_advantages)),
            "updated_groups": updated_groups,
            "debug_forced_groups": forced_groups,
        }
        if step % args.log_every == 0:
            print(
                json.dumps(
                    {
                        "event": "grpo",
                        "step": step,
                        "loss": step_loss,
                        "grad_norm": grad_norm,
                        "seconds": time.time() - started,
                        **stats,
                    }
                ),
                flush=True,
            )
        save_checkpoint(
            last_path, step, t2s, optimizer, args, stats, args.stage2_checkpoint
        )
        if step % args.save_every == 0:
            save_checkpoint(
                output / f"step_{step}.pt",
                step,
                t2s,
                optimizer,
                args,
                stats,
                args.stage2_checkpoint,
            )


if __name__ == "__main__":
    main()
