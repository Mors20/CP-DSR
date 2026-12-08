#!/usr/bin/env python3
"""CDSD Stage 1: Mandarin wav2vec2 SSL/ASR initialization with CDSD CTC."""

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
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import jiwer
import librosa
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from pypinyin import Style, lazy_pinyin
from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor,
    Wav2Vec2ForCTC,
    HubertForCTC,
)
from transformers.trainer_utils import get_last_checkpoint


DEFAULT_BASE = _cpdsr_path('models/mandarin-wav2vec2-aishell1')


def phonological_units(text: str) -> list[str]:
    """Represent each Han character as initial, final, and lexical tone."""
    units = []
    for char in text:
        initial = lazy_pinyin(char, style=Style.INITIALS, strict=True, errors=lambda x: list(x))[0]
        final_tone = lazy_pinyin(char, style=Style.FINALS_TONE3, strict=True,
                                 neutral_tone_with_five=True, errors=lambda x: list(x))[0]
        if final_tone and final_tone[-1] in "12345":
            final, tone = final_tone[:-1], final_tone[-1]
            units.extend((f"I:{initial or 'none'}", f"F:{final}", f"T:{tone}"))
        else:
            units.append(f"O:{char}")
    return units


def encode_phonological_rows(rows: list[dict], out_dir: str,
                             mapping: dict | None = None) -> tuple[list[dict], dict]:
    if mapping is None:
        symbols = sorted({unit for row in rows for unit in phonological_units(row["text_norm"])} | {"O:[UNK]"})
        if len(symbols) > 0x1900:
            raise ValueError(f"Too many phonological symbols: {len(symbols)}")
        symbol_to_char = {symbol: chr(0xE000 + i) for i, symbol in enumerate(symbols)}
        mapping = {"symbol_to_char": symbol_to_char,
                   "char_to_symbol": {v: k for k, v in symbol_to_char.items()},
                   "num_symbols": len(symbols)}
    else:
        symbol_to_char = mapping["symbol_to_char"]
    # Wav2Vec2CTCTokenizer is character based. One private-use code point per
    # phonological symbol gives CTC one class per initial/final/tone unit.
    encoded = []
    for row in rows:
        copy = dict(row)
        copy["text_norm"] = "".join(symbol_to_char.get(x, symbol_to_char["O:[UNK]"])
                                    for x in phonological_units(row["text_norm"]))
        encoded.append(copy)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir, "phonological_units.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    return encoded, mapping


class MandarinWav2Vec2ForCTC(Wav2Vec2ForCTC):
    """Matches the LayerNorm+Linear CTC head used by kehanlu's ESPnet model."""
    def __init__(self, config):
        super().__init__(config)
        self.lm_head = nn.Sequential(nn.LayerNorm(config.hidden_size), self.lm_head)


def load_rows(path: str, limit: int = 0) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = _cpdsr_json_loads(line)
            if row.get("src") and row.get("text_norm"):
                rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def build_processor(out_dir: str, train_rows: list[dict], base: str, fresh_vocab: bool = False):
    try:
        base_processor = Wav2Vec2Processor.from_pretrained(base, local_files_only=True)
        base_vocab = ({base_processor.tokenizer.pad_token: 0,
                       base_processor.tokenizer.unk_token: 1,
                       base_processor.tokenizer.word_delimiter_token: 2}
                      if fresh_vocab else base_processor.tokenizer.get_vocab())
        feature_extractor = base_processor.feature_extractor
        unk_token = base_processor.tokenizer.unk_token
        pad_token = base_processor.tokenizer.pad_token
        delimiter = base_processor.tokenizer.word_delimiter_token
    except (OSError, ValueError):
        # SSL-only checkpoints (for example TencentGameMate Chinese HuBERT) do
        # not ship an ASR tokenizer. Build the complete CTC alphabet from the
        # training partition and keep pad as the CTC blank.
        base_vocab = {"[PAD]": 0, "[UNK]": 1, "|": 2}
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            base, local_files_only=True, return_attention_mask=True
        )
        unk_token, pad_token, delimiter = "[UNK]", "[PAD]", "|"
    vocab = dict(sorted(base_vocab.items(), key=lambda item: item[1]))
    chars = sorted({char for row in train_rows for char in row["text_norm"]})
    for char in chars:
        if char not in vocab:
            vocab[char] = len(vocab)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    vocab_path = Path(out_dir) / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    tokenizer = Wav2Vec2CTCTokenizer(str(vocab_path),
        unk_token=unk_token, pad_token=pad_token,
        word_delimiter_token=delimiter)
    print(f"[vocab] base={len(base_vocab)} union={len(vocab)} "
          f"inherited_train_chars={sum(c in base_vocab for c in chars)}/{len(chars)}", flush=True)
    feature_extractor.return_attention_mask = True
    return Wav2Vec2Processor(feature_extractor=feature_extractor,
                             tokenizer=tokenizer), base_vocab


def load_expand_model(base, processor, base_vocab):
    config_path = Path(base) / "config.json"
    config = _cpdsr_json_loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") == "hubert":
        model = HubertForCTC.from_pretrained(
            base,
            local_files_only=True,
            vocab_size=len(processor.tokenizer),
            pad_token_id=processor.tokenizer.pad_token_id,
            ctc_loss_reduction="mean",
            ctc_zero_infinity=True,
            ignore_mismatched_sizes=True,
        )
        print(f"[model] HuBERT hidden={model.config.hidden_size} "
              f"layers={model.config.num_hidden_layers}", flush=True)
        return model
    model = MandarinWav2Vec2ForCTC.from_pretrained(base, local_files_only=True)
    old_head = model.lm_head[1]
    new_head = nn.Linear(model.config.hidden_size, len(processor.tokenizer))
    nn.init.normal_(new_head.weight, mean=0.0, std=model.config.initializer_range)
    nn.init.zeros_(new_head.bias)
    new_vocab = processor.tokenizer.get_vocab()
    with torch.no_grad():
        for token, old_id in base_vocab.items():
            new_id = new_vocab.get(token)
            if new_id is not None and old_id < old_head.out_features:
                new_head.weight[new_id].copy_(old_head.weight[old_id])
                new_head.bias[new_id].copy_(old_head.bias[old_id])
    model.lm_head[1] = new_head
    model.config.vocab_size = len(processor.tokenizer)
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    return model


class DifferentialLRTrainer(Trainer):
    def __init__(self, *args, head_lr=2e-4, **kwargs):
        self.head_lr = head_lr
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is None:
            head = list(self.model.lm_head.parameters())
            head_ids = {id(p) for p in head}
            backbone = [p for p in self.model.parameters() if id(p) not in head_ids]
            self.optimizer = torch.optim.AdamW([
                {"params": backbone, "lr": self.args.learning_rate,
                 "weight_decay": self.args.weight_decay},
                {"params": head, "lr": self.head_lr, "weight_decay": self.args.weight_decay},
            ], betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon)
        return self.optimizer


class CDSDDataset(Dataset):
    def __init__(self, rows: list[dict], processor: Wav2Vec2Processor, name: str):
        self.rows = rows
        self.processor = processor
        self.labels = [processor.tokenizer(row["text_norm"]).input_ids for row in rows]
        print(f"[dataset] {name}: {len(rows)} utterances", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        wav, _ = librosa.load(row["src"], sr=16000, mono=True)
        if wav.size < 400:
            raise RuntimeError(f"Audio is too short: {row['src']}")
        values = self.processor.feature_extractor(
            wav.astype(np.float32), sampling_rate=16000
        ).input_values[0]
        return {"input_values": values, "labels": self.labels[index]}


@dataclass
class Collator:
    processor: Wav2Vec2Processor

    def __call__(self, features):
        audio = [{"input_values": item["input_values"]} for item in features]
        labels = [{"input_ids": item["labels"]} for item in features]
        batch = self.processor.feature_extractor.pad(audio, padding=True, return_tensors="pt")
        padded = self.processor.tokenizer.pad(labels, padding=True, return_tensors="pt")
        batch["labels"] = padded["input_ids"].masked_fill(padded["attention_mask"].ne(1), -100)
        return batch


def metric_fn(processor):
    def compute(prediction):
        predicted = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
        predicted = [row[row >= 0] for row in predicted]
        hypotheses = processor.batch_decode(predicted)
        labels = prediction.label_ids.copy()
        labels[labels == -100] = processor.tokenizer.pad_token_id
        references = processor.batch_decode(labels, group_tokens=False)
        ref_chars = sum(len(x) for x in references)
        hyp_chars = sum(len(x) for x in hypotheses)
        return {"cer": jiwer.cer(references, hypotheses),
                "empty_rate": sum(not x for x in hypotheses) / max(1, len(hypotheses)),
                "length_ratio": hyp_chars / max(1, ref_chars)}

    return compute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--dev_manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--head_lr", type=float, default=2e-4)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dev_limit", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overfit_gate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--label_mode", choices=("character", "initial_final_tone"), default="character")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    all_train_rows = load_rows(args.train_manifest)
    all_dev_rows = load_rows(args.dev_manifest, 16 if args.smoke else args.dev_limit)
    if args.label_mode == "initial_final_tone":
        all_train_rows, mapping = encode_phonological_rows(all_train_rows, args.out)
        all_dev_rows, _ = encode_phonological_rows(all_dev_rows, args.out, mapping)
        print(f"[labels] initial_final_tone symbols={mapping['num_symbols']}", flush=True)
    train_rows = all_train_rows[:48] if args.smoke else all_train_rows
    dev_rows = all_dev_rows
    if args.overfit_gate:
        train_rows = all_train_rows[:128]
        dev_rows = train_rows
    processor, base_vocab = build_processor(
        args.out, all_train_rows, args.base,
        fresh_vocab=args.label_mode == "initial_final_tone")
    train_chars = set().union(*(set(row["text_norm"]) for row in all_train_rows))
    dev_chars = set().union(*(set(row["text_norm"]) for row in dev_rows))
    unseen = sorted(dev_chars - train_chars)
    print(f"[coverage] dev unseen characters={len(unseen)} {''.join(unseen[:50])}", flush=True)

    model = load_expand_model(args.base, processor, base_vocab)
    model.config.ctc_loss_reduction = "mean"
    model.config.ctc_zero_infinity = True
    model.freeze_feature_encoder()
    model.config.use_cache = False

    training_args = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        eval_strategy="steps",
        max_steps=8 if args.smoke else (4000 if args.overfit_gate else args.max_steps),
        bf16=True,
        gradient_checkpointing=False,
        save_steps=8 if args.smoke else (500 if args.overfit_gate else args.eval_steps),
        eval_steps=4 if args.smoke else (500 if args.overfit_gate else args.eval_steps),
        logging_steps=1 if args.smoke else (10 if args.overfit_gate else 50),
        learning_rate=args.lr,
        weight_decay=0.005,
        warmup_steps=2 if args.smoke else (25 if args.overfit_gate else args.warmup_steps),
        save_total_limit=3,
        dataloader_num_workers=args.workers,
        ddp_find_unused_parameters=True,
        report_to=[],
    )
    trainer = DifferentialLRTrainer(
        model=model,
        args=training_args,
        train_dataset=CDSDDataset(train_rows, processor, "train"),
        eval_dataset=CDSDDataset(dev_rows, processor, "dev"),
        data_collator=Collator(processor),
        tokenizer=processor.feature_extractor,
        compute_metrics=metric_fn(processor),
        preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(-1),
        head_lr=args.head_lr,
    )
    checkpoint = get_last_checkpoint(args.out) if args.resume and os.path.isdir(args.out) else None
    print(f"[resume] {checkpoint or 'fresh'}", flush=True)
    from manual_training import train_continuously
    train_continuously(trainer, checkpoint, processor.save_pretrained)
    trainer.save_model(args.out)
    processor.save_pretrained(args.out)
    if args.overfit_gate:
        metrics = trainer.evaluate()
        Path(args.out, "gate_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        passed = (metrics["eval_cer"] < 0.15 and metrics["eval_empty_rate"] == 0.0
                  and 0.75 <= metrics["eval_length_ratio"] <= 1.25)
        print(f"[overfit-gate] pass={passed} metrics={metrics}", flush=True)
        if not passed:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
