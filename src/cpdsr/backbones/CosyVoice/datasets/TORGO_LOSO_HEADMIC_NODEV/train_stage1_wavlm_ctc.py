#!/usr/bin/env python3
"""TORGO LOSO Stage 1: canonical WavLM-large lowercase character CTC."""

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
import os
import re
from dataclasses import dataclass

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import jiwer
import librosa
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    Trainer, TrainingArguments, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor, WavLMForCTC,
)
from transformers.trainer_utils import get_last_checkpoint


DEFAULT_BASE = _cpdsr_path('models/wavlm-large')
CTC_CHARS = "abcdefghijklmnopqrstuvwxyz'"
KEEP_RE = re.compile(r"[^a-z' ]+")
WS_RE = re.compile(r"\s+")


def norm_text(text):
    return WS_RE.sub(" ", KEEP_RE.sub(" ", str(text).lower())).strip()


def file_md5(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_processor(out_dir):
    vocab = {char: index for index, char in enumerate(CTC_CHARS)}
    vocab["|"] = len(vocab)
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    os.makedirs(out_dir, exist_ok=True)
    vocab_path = os.path.join(out_dir, "vocab.json")
    with open(vocab_path, "w", encoding="utf-8") as handle:
        json.dump(vocab, handle, ensure_ascii=False)
    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_path, unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|"
    )
    extractor = Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0,
        do_normalize=True, return_attention_mask=True,
    )
    return Wav2Vec2Processor(feature_extractor=extractor, tokenizer=tokenizer)


class ManifestDataset(Dataset):
    def __init__(self, path, processor, limit=0):
        self.processor = processor
        self.items = []
        self.mics = []
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = _cpdsr_json_loads(line)
                text = norm_text(row.get("text_norm") or row.get("text") or "")
                if row.get("src") and text:
                    self.items.append((row["src"], processor.tokenizer(text).input_ids))
                    src = str(row["src"])
                    if "/wav_headMic/" in src:
                        self.mics.append("headMic")
                    elif "/wav_arrayMic/" in src:
                        self.mics.append("arrayMic")
                    else:
                        self.mics.append(str(row.get("mic") or row.get("dataset") or "other"))
                if limit and len(self.items) >= limit:
                    break
        print(f"[dataset] {path}: {len(self.items)}", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, labels = self.items[index]
        audio, _ = librosa.load(path, sr=16000, mono=True)
        if audio.size < 400:
            raise ValueError(f"audio too short: {path}")
        values = self.processor.feature_extractor(
            audio, sampling_rate=16000
        ).input_values[0]
        return {"input_values": values, "labels": labels}


@dataclass
class Collator:
    processor: object

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_values": item["input_values"]} for item in features],
            padding=True, return_tensors="pt",
        )
        labels = self.processor.tokenizer.pad(
            [{"input_ids": item["labels"]} for item in features],
            padding=True, return_tensors="pt",
        )
        batch["labels"] = labels["input_ids"].masked_fill(
            labels["attention_mask"].ne(1), -100
        )
        return batch


class LengthAwareCTCTrainer(Trainer):
    """Return only valid greedy CTC IDs; training loss/forward are unchanged."""

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss, logits, labels = super().prediction_step(
            model, inputs, prediction_loss_only, ignore_keys=ignore_keys
        )
        if logits is None:
            return loss, logits, labels
        if isinstance(logits, tuple):
            logits = logits[0]
        unwrapped = self.accelerator.unwrap_model(model)
        lengths = unwrapped._get_feat_extract_output_lengths(
            inputs["attention_mask"].sum(-1)
        ).to(logits.device)
        ids = logits.argmax(-1)
        invalid = torch.arange(ids.shape[1], device=ids.device)[None, :] >= lengths[:, None]
        ids = ids.masked_fill(invalid, unwrapped.config.pad_token_id)
        return loss, ids, labels


def metric(processor, eval_mics):
    def compute(prediction):
        ids = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
        # Trainer pads between evaluation batches with -100, not the CTC blank.
        ids = np.asarray(ids).copy()
        ids[ids == -100] = processor.tokenizer.pad_token_id
        hypotheses = processor.batch_decode(ids)
        labels = prediction.label_ids.copy()
        labels[labels == -100] = processor.tokenizer.pad_token_id
        references = processor.batch_decode(labels, group_tokens=False)
        hypotheses = [text if text.strip() else "<e>" for text in hypotheses]
        references = [text if text.strip() else "<e>" for text in references]
        result = {"wer": jiwer.wer(references, hypotheses), "cer": jiwer.cer(references, hypotheses)}
        for mic in ("headMic", "arrayMic"):
            indices = [index for index, value in enumerate(eval_mics) if value == mic]
            if indices:
                mic_refs = [references[index] for index in indices]
                mic_hyps = [hypotheses[index] for index in indices]
                result[f"wer_{mic}"] = jiwer.wer(mic_refs, mic_hyps)
                result[f"cer_{mic}"] = jiwer.cer(mic_refs, mic_hyps)
                result[f"n_{mic}"] = len(indices)
        return result
    return compute


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--train_manifest", required=True)
    parser.add_argument("--val_manifest", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--test_speaker", required=True)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--bs", type=int, default=8)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--eval_steps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)

    processor = build_processor(args.out)
    model = WavLMForCTC.from_pretrained(
        args.base, ctc_loss_reduction="mean", ctc_zero_infinity=True,
        pad_token_id=processor.tokenizer.pad_token_id, vocab_size=len(processor.tokenizer),
        ignore_mismatched_sizes=True, mask_time_prob=0.05, mask_feature_prob=0.05,
    )
    model.freeze_feature_encoder()
    model.config.use_cache = False
    model.config.loso_fold = args.fold
    model.config.loso_test_speaker = args.test_speaker
    model.config.train_manifest_md5 = file_md5(args.train_manifest)
    model.config.dev_manifest_md5 = file_md5(args.val_manifest)

    train = ManifestDataset(args.train_manifest, processor, 32 if args.smoke else 0)
    dev = ManifestDataset(args.val_manifest, processor, 8 if args.smoke else 0)
    training_args = TrainingArguments(
        output_dir=args.out, per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.accum, eval_strategy="steps",
        max_steps=4 if args.smoke else args.max_steps, fp16=True,
        gradient_checkpointing=True, save_steps=4 if args.smoke else args.eval_steps,
        eval_steps=2 if args.smoke else args.eval_steps,
        logging_steps=1 if args.smoke else 50, learning_rate=args.lr,
        weight_decay=0.005, warmup_steps=1 if args.smoke else args.warmup,
        save_total_limit=3, save_only_model=True,
        dataloader_num_workers=args.workers, report_to=[],
    )
    trainer = LengthAwareCTCTrainer(
        model=model, args=training_args, train_dataset=train, eval_dataset=dev,
        data_collator=Collator(processor), tokenizer=processor.feature_extractor,
        compute_metrics=metric(processor, dev.mics),
    )
    checkpoint = get_last_checkpoint(args.out) if args.resume else None
    from manual_training import train_continuously
    train_continuously(trainer, checkpoint, processor.save_pretrained)
    trainer.save_model(args.out)
    processor.save_pretrained(args.out)
    metadata = {
        "fold": args.fold, "test_speaker": args.test_speaker,
        "train_manifest": args.train_manifest, "train_manifest_md5": file_md5(args.train_manifest),
        "dev_manifest": args.val_manifest, "dev_manifest_md5": file_md5(args.val_manifest),
        "base": args.base, "max_steps": 4 if args.smoke else args.max_steps,
    }
    with open(os.path.join(args.out, "loso_metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print("[done]", json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
