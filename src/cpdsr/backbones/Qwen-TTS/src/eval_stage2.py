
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
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor

from ctc_frontend import AudioEncoder, FrozenCTCFrontend
from qwen_conditioned import (
    CTCConditionedQwen,
    decode_generated_with_prompt,
    inject_attention_lora,
)
from train_stage2 import (
    get_codec_codes,
    get_ctc_features,
    read_rows,
    role_ids,
    select_validation_rows,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ctc-checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt-wav", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    from qwen_tts.core.models.modeling_qwen3_tts import (
        Qwen3TTSForConditionalGeneration,
    )

    device = torch.device("cuda")
    state = _cpdsr_checkpoint_load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = state.get("args", {})
    x_vector_only = bool(saved_args.get("x_vector_only", False))
    qwen = Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device).eval()
    if int(saved_args.get("lora_r", 0)) > 0:
        inject_attention_lora(
            qwen.talker,
            rank=int(saved_args["lora_r"]),
            alpha=int(saved_args.get("lora_alpha", 8)),
            dropout=float(saved_args.get("lora_dropout", 0.0)),
        )
    qwen.speech_tokenizer.model.to(device)
    qwen.speech_tokenizer.device = device
    frontend = FrozenCTCFrontend(args.ctc_checkpoint, device)
    audio_encoder = AudioEncoder(
        input_dim=frontend.output_dim,
        output_dim=qwen.config.talker_config.hidden_size,
    ).to(device=device, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(args.model, fix_mistral_regex=True)
    model = CTCConditionedQwen(
        qwen, audio_encoder, role_ids(processor, device)
    ).to(device)
    model.audio_encoder.load_state_dict(state["audio_encoder"])
    model.talker.load_state_dict(
        state["talker"], strict=int(saved_args.get("lora_r", 0)) <= 0
    )
    model.eval()

    prompt_audio, prompt_rate = librosa.load(args.prompt_wav, sr=24000, mono=True)
    speaker = qwen.extract_speaker_embedding(prompt_audio, prompt_rate).to(
        device=device, dtype=torch.bfloat16
    )
    if x_vector_only:
        prompt_condition = None
        prompt_codes = None
    else:
        prompt_raw = get_ctc_features(
            frontend, [args.prompt_wav], args.cache_dir, device
        )[0]
        prompt_condition = model.audio_encoder.encode_list([prompt_raw])[0]
        prompt_codes = get_codec_codes(
            qwen.speech_tokenizer, [args.prompt_wav], args.cache_dir, device
        )[0]

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.manifest)
    rows = (
        select_validation_rows(rows, args.limit)
        if args.balanced
        else rows[: args.limit]
    )
    metadata = output / "metadata_step_qwen.jsonl"
    with metadata.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            source_raw = get_ctc_features(
                frontend, [row["src"]], args.cache_dir, device
            )[0]
            source_condition = model.audio_encoder.encode_list([source_raw])[0]
            codes = model.generate_one(
                prompt_condition,
                source_condition,
                prompt_codes,
                speaker,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.sample,
            )
            if x_vector_only:
                wavs, sample_rate = qwen.speech_tokenizer.decode(
                    [{"audio_codes": codes}]
                )
            else:
                wavs, sample_rate = decode_generated_with_prompt(
                    qwen.speech_tokenizer, prompt_codes, codes
                )
            tag = row.get("tag") or f"{index:05d}"
            wav_path = output / f"{tag}_full.wav"
            sf.write(wav_path, wavs[0], sample_rate)
            record = {
                "tag": tag,
                "src": row["src"],
                "ref": row.get("text_norm") or row.get("text"),
                "group": row.get("group"),
                "wav": str(wav_path),
                "codec_frames": int(codes.shape[0]),
                "checkpoint": args.checkpoint,
                "conditioning": (
                    "x_vector_only" if x_vector_only else "prompt_icl"
                ),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
