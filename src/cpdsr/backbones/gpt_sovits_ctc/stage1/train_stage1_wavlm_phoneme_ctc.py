#!/usr/bin/env python3
"""WavLM-large Stage 1 using official MaskGCT phoneme-token CTC labels."""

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

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import jiwer
import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    Trainer,
    TrainingArguments,
    Wav2Vec2FeatureExtractor,
    WavLMForCTC,
)
from transformers.trainer_utils import get_last_checkpoint


PHONE_VOCAB_SIZE = 363
CTC_BLANK = PHONE_VOCAB_SIZE
CTC_VOCAB_SIZE = PHONE_VOCAB_SIZE + 1
BASE = (
    _cpdsr_path('models/wavlm-large')
)


def load_phone_vocab(path):
    data = _cpdsr_json_load(open(path, "r", encoding="utf-8"))
    vocab = data.get("vocab", data)
    if len(vocab) != PHONE_VOCAB_SIZE:
        raise ValueError(f"expected 363 MaskGCT phones, got {len(vocab)}")
    if sorted(int(v) for v in vocab.values()) != list(range(PHONE_VOCAB_SIZE)):
        raise ValueError("MaskGCT phone IDs are not contiguous 0..362")
    return vocab


def save_frontend_metadata(out_dir, phone_vocab, feature_extractor):
    os.makedirs(out_dir, exist_ok=True)
    ctc_vocab = dict(phone_vocab)
    ctc_vocab["<ctc_blank>"] = CTC_BLANK
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(ctc_vocab, f, ensure_ascii=False, indent=2)
    with open(
        os.path.join(out_dir, "maskgct_phone_vocab.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(
            {
                "vocab": phone_vocab,
                "ctc_blank_id": CTC_BLANK,
                "source": "Amphion MaskGCT PhonemeBpeTokenizer vocab.json",
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    feature_extractor.save_pretrained(out_dir)


class PairsDS(Dataset):
    def __init__(self, jsonl, feature_extractor, limit=0):
        self.feature_extractor = feature_extractor
        self.items = []
        with open(jsonl, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                row = _cpdsr_json_loads(line)
                wav = row.get("src")
                labels = [int(x) for x in row.get("phone_ids", [])]
                if not wav or not labels:
                    continue
                if min(labels) < 0 or max(labels) >= PHONE_VOCAB_SIZE:
                    raise ValueError(f"bad phone ID at {jsonl}:{line_no}")
                self.items.append((wav, labels))
                if limit and len(self.items) >= limit:
                    break
        print(f"[ds] {os.path.basename(jsonl)}: {len(self.items)} utts", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        wav_path, labels = self.items[index]
        try:
            wav, _ = librosa.load(wav_path, sr=16000, mono=True)
        except Exception:
            wav = np.zeros(16000, dtype=np.float32)
        if wav.size < 400:
            wav = np.zeros(16000, dtype=np.float32)
        values = self.feature_extractor(
            wav, sampling_rate=16000
        ).input_values[0]
        return {"input_values": values, "labels": labels}


@dataclass
class Collator:
    feature_extractor: object

    def __call__(self, features):
        inputs = [{"input_values": f["input_values"]} for f in features]
        batch = self.feature_extractor.pad(
            inputs, padding=True, return_tensors="pt"
        )
        max_len = max(len(f["labels"]) for f in features)
        labels = torch.full(
            (len(features), max_len), -100, dtype=torch.long
        )
        for i, feature in enumerate(features):
            values = torch.tensor(feature["labels"], dtype=torch.long)
            labels[i, : values.numel()] = values
        batch["labels"] = labels
        return batch


def collapse_ctc(ids):
    out = []
    previous = None
    for token in ids:
        token = int(token)
        if token == -100:
            continue
        if token != previous and token != CTC_BLANK:
            out.append(token)
        previous = token
    return out


def make_metric(id_to_phone):
    def render(ids, collapse):
        seq = collapse_ctc(ids) if collapse else [
            int(x) for x in ids if int(x) not in (-100, CTC_BLANK)
        ]
        return " ".join(id_to_phone[x] for x in seq) or "<eps>"

    def compute(pred):
        ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        hypotheses = [render(row, True) for row in ids]
        references = [render(row, False) for row in pred.label_ids]
        return {
            "per": jiwer.wer(references, hypotheses),
            "phone_cer": jiwer.cer(references, hypotheses),
        }

    return compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_manifest", required=True)
    ap.add_argument("--val_manifest", required=True)
    ap.add_argument("--phone_vocab", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval_steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_limit", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save_optimizer", action="store_true")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    phone_vocab = load_phone_vocab(args.phone_vocab)
    id_to_phone = {int(v): k for k, v in phone_vocab.items()}
    feature_extractor = Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    )
    save_frontend_metadata(args.out, phone_vocab, feature_extractor)

    model = WavLMForCTC.from_pretrained(
        BASE,
        ctc_loss_reduction="mean",
        ctc_zero_infinity=True,
        pad_token_id=CTC_BLANK,
        vocab_size=CTC_VOCAB_SIZE,
        ignore_mismatched_sizes=True,
        mask_time_prob=0.05,
        mask_feature_prob=0.05,
    )
    model.freeze_feature_encoder()
    model.config.use_cache = False
    model.config.ctc_blank_id = CTC_BLANK
    model.config.maskgct_phone_vocab_size = PHONE_VOCAB_SIZE

    train_ds = PairsDS(
        args.train_manifest,
        feature_extractor,
        limit=(64 if args.smoke else args.limit),
    )
    val_ds = PairsDS(
        args.val_manifest,
        feature_extractor,
        limit=(16 if args.smoke else args.val_limit),
    )
    training_args = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.accum,
        eval_strategy="steps",
        max_steps=(8 if args.smoke else args.max_steps),
        fp16=True,
        gradient_checkpointing=True,
        save_strategy=("no" if args.smoke else "steps"),
        save_steps=(8 if args.smoke else args.eval_steps),
        eval_steps=(4 if args.smoke else args.eval_steps),
        logging_steps=(1 if args.smoke else 50),
        learning_rate=args.lr,
        weight_decay=0.005,
        warmup_steps=(2 if args.smoke else args.warmup),
        save_total_limit=1,
        save_only_model=not args.save_optimizer,
        dataloader_num_workers=args.workers,
        dataloader_pin_memory=True,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=Collator(feature_extractor),
        tokenizer=feature_extractor,
        compute_metrics=make_metric(id_to_phone),
        preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(-1),
    )
    checkpoint = (
        get_last_checkpoint(args.out)
        if args.resume and os.path.isdir(args.out)
        else None
    )
    if checkpoint:
        print(f"[resume] {checkpoint}", flush=True)
    from manual_training import train_continuously
    train_continuously(trainer, checkpoint, lambda out: save_frontend_metadata(out, phone_vocab, feature_extractor))
    if not args.smoke:
        trainer.save_model(args.out)
        save_frontend_metadata(args.out, phone_vocab, feature_extractor)
        completion = {
            "status": "complete",
            "global_step": trainer.state.global_step,
        }
        marker = os.path.join(args.out, "STAGE1_COMPLETE.json")
        with open(marker + ".tmp", "w", encoding="utf-8") as f:
            json.dump(completion, f, ensure_ascii=False, indent=2)
        os.replace(marker + ".tmp", marker)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
