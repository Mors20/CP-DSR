#!/usr/bin/env python3
"""Generate GPT-SoVITS semantics from CP-DSR continuous speech conditions."""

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
import torch.nn.functional as F

from audit_semantic_only_decoder import (
    DictToAttrRecursive,
    decode_semantic_only,
    load_wav,
)
from predicted_phone_bridge import (
    load_id_to_phone,
    predict_gpt_sovits_phone_ids,
)
from train_gpt_sovits_ctc_ar import (
    PairDataset,
    SemanticCache,
    build_condition,
    inject_lora,
    speaker_id,
)


@torch.no_grad()
def generate_semantic(
    t2s,
    condition,
    prompt_semantic,
    max_new_tokens,
    decode_strategy="greedy",
    min_new_tokens=0,
    top_k=15,
    top_p=1.0,
    temperature=1.0,
    repetition_penalty=1.35,
    sample_fn=None,
):
    x = t2s.ar_text_position(condition.unsqueeze(0))
    y = prompt_semantic.reshape(1, -1).long()
    prompt_length = y.shape[1]
    generated = []
    for step in range(max_new_tokens):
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
        logits = t2s.ar_predict_layer(hidden[:, -1])
        if step < min_new_tokens:
            logits = logits[:, :-1]
        if decode_strategy == "official_sample":
            if sample_fn is None:
                raise ValueError("sample_fn is required for official_sample")
            sampled, _ = sample_fn(
                logits.clone(),
                y if y.shape[1] else None,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
            )
            token = int(sampled[0, 0].item())
            argmax_token = int(logits.argmax(-1).item())
            stop = token == int(t2s.EOS) or argmax_token == int(t2s.EOS)
        else:
            token = int(logits.argmax(-1).item())
            stop = token == int(t2s.EOS)
        if stop:
            break
        generated.append(token)
        next_token = torch.tensor([[token]], dtype=torch.long, device=x.device)
        y = torch.cat([y, next_token], 1)
    return torch.tensor(generated, dtype=torch.long, device=x.device), prompt_length


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i]
        for j, hyp in enumerate(hypothesis, 1):
            current.append(
                min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (ref != hyp))
            )
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpdsr_root", required=True)
    parser.add_argument("--gpt_sovits", required=True)
    parser.add_argument("--gpt_ckpt", required=True)
    parser.add_argument("--sovits_ckpt", required=True)
    parser.add_argument("--hubert", required=True)
    parser.add_argument("--frontend_ckpt", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--stage3_checkpoint",
        default="",
        help="Optional GPT-SoVITS GRPO LoRA checkpoint applied after Stage 2.",
    )
    parser.add_argument("--prompt_manifest", required=True)
    parser.add_argument("--fixed_reference_manifest", default="")
    parser.add_argument("--test_manifest", required=True)
    parser.add_argument("--semantic_cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overfit_rows", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=600)
    parser.add_argument(
        "--ar_decode",
        choices=("greedy", "official_sample"),
        default="greedy",
    )
    parser.add_argument("--min_new_tokens", type=int, default=0)
    parser.add_argument("--top_k", type=int, default=15)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--repetition_penalty", type=float, default=1.35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--semantic_source",
        choices=("predicted", "ground_truth"),
        default="predicted",
    )
    parser.add_argument(
        "--decoder_phone_mode",
        choices=("dummy", "oracle", "ctc_predicted"),
        default="dummy",
    )
    parser.add_argument(
        "--acoustic_reference",
        choices=("prompt", "target"),
        default="prompt",
    )
    parser.add_argument(
        "--prompt_strategy",
        choices=("first", "longest_target"),
        default="first",
    )
    parser.add_argument("--device", default="cuda")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    root = os.path.abspath(args.gpt_sovits)
    sys.path[:0] = [
        os.path.join(args.cpdsr_root, "core"),
        os.path.join(args.cpdsr_root, "stage2_prefix"),
        root,
        os.path.join(root, "GPT_SoVITS"),
    ]
    from AR.models.t2s_model import Text2SemanticDecoder
    from AR.models.utils import sample as official_sample
    import AR.modules.patched_mha_with_cache as patched_mha
    from cosy_core import Wav2VecFrontend
    from feature_extractor import cnhubert
    from module import commons
    from module.mel_processing import spectrogram_torch
    from module.models import SynthesizerTrn
    from text import cleaned_text_to_sequence
    from text.cleaner import clean_text
    from train_prefix import AudioEncoder

    patched_mha._in_projection = F._in_projection
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    trained = _cpdsr_checkpoint_load(args.checkpoint, map_location="cpu")
    base = _cpdsr_checkpoint_load(args.gpt_ckpt, map_location="cpu", weights_only=False)
    t2s = Text2SemanticDecoder(base["config"]).to(device)
    t2s.load_state_dict(
        {key.removeprefix("model."): value for key, value in base["weight"].items()},
        strict=True,
    )
    saved_args = trained.get("args", {})
    t2s_tuning = saved_args.get("t2s_tuning", "lora")
    prompt_mode = saved_args.get("prompt_mode", "paired")
    if t2s_tuning == "lora":
        inject_lora(
            t2s,
            int(saved_args.get("lora_r", 2)),
            int(saved_args.get("lora_alpha", 8)),
        )
    elif t2s_tuning != "full":
        raise ValueError(f"unsupported t2s_tuning: {t2s_tuning}")
    t2s.load_state_dict(trained["t2s_trainable"], strict=False)
    if args.stage3_checkpoint:
        stage3 = _cpdsr_checkpoint_load(args.stage3_checkpoint, map_location="cpu", weights_only=False)
        stage3_format = stage3.get("format")
        stage3_args = stage3.get("args", {})
        if stage3_format == "cpdsr_gpt_sovits_grpo_fullt2s_v2":
            if "policy_t2s" not in stage3:
                raise RuntimeError("full-T2S Stage-3 checkpoint missing policy_t2s")
            incompatible = t2s.load_state_dict(stage3["policy_t2s"], strict=True)
            print(
                f"[stage3] format=fullt2s checkpoint={args.stage3_checkpoint} "
                f"step={stage3.get('step')}",
                flush=True,
            )
        else:
            inject_lora(
                t2s,
                int(stage3_args.get("lora_rank", 8)),
                int(stage3_args.get("lora_alpha", 16)),
            )
            incompatible = t2s.load_state_dict(stage3["lora"], strict=False)
            unexpected = [
                key for key in incompatible.unexpected_keys if "parametrizations" in key
            ]
            if unexpected:
                raise RuntimeError(f"unexpected Stage-3 LoRA keys: {unexpected}")
            print(
                f"[stage3] format=lora checkpoint={args.stage3_checkpoint} "
                f"step={stage3.get('step')}",
                flush=True,
            )
    t2s.eval()

    frontend = Wav2VecFrontend(args.frontend_ckpt, device, unfreeze_top=0).eval()
    audio_encoder = AudioEncoder(out_dim=896).to(device)
    audio_encoder.load_state_dict(trained["audio_encoder"])
    audio_encoder.eval()
    adapter = torch.nn.Sequential(
        torch.nn.Linear(896, 512), torch.nn.LayerNorm(512)
    ).to(device)
    adapter.load_state_dict(trained["adapter"])
    adapter.eval()

    sovits_checkpoint = _cpdsr_checkpoint_load(
        args.sovits_ckpt, map_location="cpu", weights_only=False
    )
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
    cnhubert.cnhubert_base_path = args.hubert
    ssl_model = cnhubert.get_model().eval().to(device)
    semantic_cache = SemanticCache(
        sovits, ssl_model, args.semantic_cache, device
    )

    prompt_data = PairDataset(args.prompt_manifest)
    fixed_reference = None
    if args.fixed_reference_manifest:
        fixed_rows = PairDataset(args.fixed_reference_manifest).rows
        if len(fixed_rows) != 1:
            raise ValueError("fixed reference must contain exactly one training-side row")
        fixed_reference = fixed_rows[0]
    test_data = PairDataset(args.test_manifest)
    if args.overfit_rows:
        test_data.restrict_to_one_speaker(args.overfit_rows)
        prompt_data = test_data
    rows = test_data.rows[: args.limit or None]
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    metadata = open(output / "metadata.jsonl", "w", encoding="utf-8")
    total_edits = total_gt = 0
    blank = int(frontend.model.config.pad_token_id)
    id_to_phone = load_id_to_phone(args.frontend_ckpt)
    for index, target in enumerate(rows):
        candidates = [
            prompt_data.rows[i]
            for i in prompt_data.by_speaker.get(speaker_id(target), [])
            if prompt_data.rows[i]["src"] != target["src"]
        ]
        if fixed_reference is not None:
            candidates = [fixed_reference]
        if not candidates:
            raise ValueError(f"no distinct same-speaker prompt for {target['src']}")
        prompt = (
            candidates[0]
            if args.prompt_strategy == "first"
            else max(
                candidates,
                key=lambda row: (
                    0.0 < float(row.get("tgt_dur") or 0.0) <= 6.0,
                    (
                        float(row.get("tgt_dur") or 0.0)
                        if float(row.get("tgt_dur") or 0.0) <= 6.0
                        else -float(row.get("tgt_dur") or 0.0)
                    ),
                    len(row.get("phone_ids", [])),
                ),
            )
        )
        condition_rows = [prompt, target] if prompt_mode == "paired" else [target]
        conditions, _ = build_condition(
            condition_rows, frontend, audio_encoder, adapter, device, blank
        )
        prompt_semantic = (
            semantic_cache.get(prompt["tgt"]).to(device)
            if prompt_mode == "paired"
            else torch.empty(0, dtype=torch.long, device=device)
        )
        gt_semantic = semantic_cache.get(target["tgt"]).to(device)
        if args.semantic_source == "predicted":
            generated, _ = generate_semantic(
                t2s,
                torch.cat(conditions, 0),
                prompt_semantic,
                args.max_new_tokens,
                decode_strategy=args.ar_decode,
                min_new_tokens=args.min_new_tokens,
                top_k=args.top_k,
                top_p=args.top_p,
                temperature=args.temperature,
                repetition_penalty=args.repetition_penalty,
                sample_fn=official_sample,
            )
        else:
            generated = gt_semantic.clone()
        edits = edit_distance(gt_semantic.tolist(), generated.tolist())
        total_edits += edits
        total_gt += int(gt_semantic.numel())

        acoustic_reference = prompt if args.acoustic_reference == "prompt" else target
        prompt_wav = torch.from_numpy(
            load_wav(acoustic_reference["tgt"], hps.data.sampling_rate)
        )
        prompt_spec = spectrogram_torch(
            prompt_wav.unsqueeze(0),
            hps.data.filter_length,
            hps.data.sampling_rate,
            hps.data.hop_length,
            hps.data.win_length,
            center=False,
        ).to(device)
        phone_diagnostics = {}
        if not generated.numel():
            audio = torch.zeros(1, device=device)
            decoder_phone_count = 0
        elif args.decoder_phone_mode == "dummy":
            audio = decode_semantic_only(
                sovits, generated.reshape(1, 1, -1), prompt_spec
            )
            decoder_phone_count = 0
        elif args.decoder_phone_mode == "oracle":
            decoder_text = (
                target.get("text_norm") or target.get("text") or ""
            ).lower()
            phones, _, _ = clean_text(decoder_text, "en", "v2")
            decoder_phones = torch.tensor(
                cleaned_text_to_sequence(phones, "v2"),
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)
            audio = sovits.decode(
                generated.reshape(1, 1, -1),
                decoder_phones,
                prompt_spec,
                noise_scale=0.1,
            )[0, 0]
            decoder_phone_count = int(decoder_phones.numel())
        else:
            decoder_phones, phone_diagnostics = predict_gpt_sovits_phone_ids(
                frontend,
                target["src"],
                device,
                blank,
                id_to_phone,
                load_wav,
                cleaned_text_to_sequence,
            )
            audio = sovits.decode(
                generated.reshape(1, 1, -1),
                decoder_phones,
                prompt_spec,
                noise_scale=0.1,
            )[0, 0]
            decoder_phone_count = int(decoder_phones.numel())
        tag = f"{index:04d}_{Path(target['src']).stem}"
        wav_path = output / f"{tag}.wav"
        sf.write(wav_path, audio.float().cpu().numpy(), hps.data.sampling_rate)
        record = {
            "tag": tag,
            "wav": str(wav_path),
            "src": target["src"],
            "tgt": target["tgt"],
            "prompt_src": prompt["src"],
            "acoustic_reference_tgt": acoustic_reference["tgt"],
            "acoustic_reference_mode": args.acoustic_reference,
            "ref": target.get("text_norm") or target.get("text") or "",
            "group": target.get("group", "ALL"),
            "generated_frames": int(generated.numel()),
            "gt_frames": int(gt_semantic.numel()),
            "semantic_edits": edits,
            "semantic_source": args.semantic_source,
            "ar_decode": args.ar_decode,
            "stage3_checkpoint": args.stage3_checkpoint or None,
            "semantic_prompt_used": prompt_mode == "paired",
            "decoder_phone_mode": args.decoder_phone_mode,
            "decoder_phone_count": decoder_phone_count,
            "target_text_or_phone_used": args.decoder_phone_mode == "oracle",
            **phone_diagnostics,
        }
        metadata.write(json.dumps(record, ensure_ascii=False) + "\n")
        metadata.flush()
        print(
            f"[{index + 1}/{len(rows)}] {tag} generated={generated.numel()} "
            f"gt={gt_semantic.numel()} token_er={edits/max(gt_semantic.numel(), 1):.4f}",
            flush=True,
        )
    metadata.close()
    print(f"[done] semantic_token_er={total_edits/max(total_gt, 1):.6f}", flush=True)


if __name__ == "__main__":
    main()
