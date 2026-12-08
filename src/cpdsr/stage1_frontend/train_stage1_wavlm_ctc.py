"""Stage 1 (WavLM-large base): lowercase character CTC on the transfer.md split.

Identical recipe/vocab to train_w2vctc_stage1_char.py — the ONLY change is the backbone:
facebook/wav2vec2-large-960h-lv60-self (ASR-finetuned)  ->  microsoft/wavlm-large (pure SSL,
94k h Libri-Light+GigaSpeech+VoxPopuli; known to be more robust on varied/atypical speech).
WavLM has NO CTC head, so the fresh char lm_head is trained from scratch; expect slower
convergence than the ASR-pretrained wav2vec2 base — hence the long default max_steps.
"""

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

import os, re, json, argparse
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np, torch, librosa
from dataclasses import dataclass
from torch.utils.data import Dataset
from transformers import (
    WavLMForCTC, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor,
    Wav2Vec2Processor, TrainingArguments, Trainer,
)
from transformers.trainer_utils import get_last_checkpoint
import jiwer

BASE = _cpdsr_path('models/wavlm-large')
# Same lowercase inventory as the char stage-1 / v7 auxiliary CTC.
CTC_CHARS = "abcdefghijklmnopqrstuvwxyz'"
KEEP_RE = re.compile(r"[^a-z' ]+")
WS_RE = re.compile(r"\s+")


def norm_text(t):
    t = KEEP_RE.sub(" ", str(t).lower())
    return WS_RE.sub(" ", t).strip()


def build_processor(out_dir):
    vocab = {c: i for i, c in enumerate(CTC_CHARS)}
    vocab["|"] = len(vocab)          # word delimiter (space)
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)      # CTC blank
    os.makedirs(out_dir, exist_ok=True)
    vpath = os.path.join(out_dir, "vocab.json")
    with open(vpath, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    tok = Wav2Vec2CTCTokenizer(
        vpath, unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|",
    )
    fe = Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0,
        do_normalize=True, return_attention_mask=True,
    )
    return Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok)


class PairsDS(Dataset):
    """Reads the transfer.md pairs manifest directly: src -> wav, text -> label."""

    def __init__(self, jsonl, proc, limit=0, min_chars=1):
        self.proc = proc
        items = []
        with open(jsonl, encoding="utf-8") as f:
            for ln in f:
                try:
                    d = _cpdsr_json_loads(ln)
                except Exception:
                    continue
                wav = d.get("src")
                txt = norm_text(d.get("text", ""))
                if not wav or len(txt) < min_chars:
                    continue
                items.append((wav, txt))
                if limit and len(items) >= limit:
                    break
        self.items = items
        self.labels = [proc.tokenizer(it[1]).input_ids for it in items]
        keep = [i for i, lab in enumerate(self.labels) if len(lab) > 0]
        self.items = [self.items[i] for i in keep]
        self.labels = [self.labels[i] for i in keep]
        print(f"[ds] {os.path.basename(jsonl)}: {len(self.items)} utts", flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        wav_path, _ = self.items[i]
        try:
            wav, _ = librosa.load(wav_path, sr=16000, mono=True)
        except Exception:
            wav = np.zeros(16000, np.float32)
        if wav.size < 400:
            wav = np.zeros(16000, np.float32)
        iv = self.proc.feature_extractor(wav, sampling_rate=16000).input_values[0]
        return {"input_values": iv, "labels": self.labels[i]}


@dataclass
class Collator:
    processor: object

    def __call__(self, features):
        inp = [{"input_values": f["input_values"]} for f in features]
        lab = [{"input_ids": f["labels"]} for f in features]
        batch = self.processor.feature_extractor.pad(inp, padding=True, return_tensors="pt")
        lb = self.processor.tokenizer.pad(lab, padding=True, return_tensors="pt")
        batch["labels"] = lb["input_ids"].masked_fill(lb["attention_mask"].ne(1), -100)
        return batch


def make_metric(proc):
    def compute(pred):
        ids = pred.predictions
        if isinstance(ids, tuple):
            ids = ids[0]
        pstr = proc.batch_decode(ids)
        lab = pred.label_ids
        lab[lab == -100] = proc.tokenizer.pad_token_id
        lstr = proc.batch_decode(lab, group_tokens=False)
        pstr = [p if p.strip() else "<e>" for p in pstr]
        lstr = [l if l.strip() else "<e>" for l in lstr]
        return {"wer": jiwer.wer(lstr, pstr), "cer": jiwer.cer(lstr, pstr)}
    return compute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=_cpdsr_path('maskgct_whisper_s2a/ckpt_wavlmctc_stage1'))
    ap.add_argument("--train_manifest",
                    default=_cpdsr_path('maskgct_whisper_s2a/piper_tgt/pairs_train_os_filt04.jsonl'))
    ap.add_argument("--val_manifest",
                    default=_cpdsr_path('maskgct_whisper_s2a/piper_tgt/pairs_val_filt04.jsonl'))
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max_steps", type=int, default=0)   # raw-SSL base: long unattended run
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval_steps", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_limit", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init_from", default="",
                    help="load weights from this checkpoint dir instead of the raw base "
                         "(continue fine-tuning with a fresh optimizer + new val set)")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    proc = build_processor(args.out)
    model = WavLMForCTC.from_pretrained(
        args.init_from or BASE,
        ctc_loss_reduction="mean", ctc_zero_infinity=True,
        pad_token_id=proc.tokenizer.pad_token_id,
        vocab_size=len(proc.tokenizer),
        ignore_mismatched_sizes=True,         # fresh char lm_head (WavLM ships none)
        mask_time_prob=0.05, mask_feature_prob=0.05,
    )
    model.freeze_feature_encoder()
    model.config.use_cache = False

    tr = PairsDS(args.train_manifest, proc, limit=(64 if args.smoke else args.limit))
    va = PairsDS(args.val_manifest, proc, limit=(16 if args.smoke else args.val_limit))

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.accum,
        eval_strategy="steps", max_steps=(8 if args.smoke else args.max_steps),
        fp16=True, gradient_checkpointing=True,
        save_steps=(8 if args.smoke else args.eval_steps),
        eval_steps=(4 if args.smoke else args.eval_steps),
        logging_steps=(1 if args.smoke else 50),
        learning_rate=args.lr, weight_decay=0.005,
        warmup_steps=(2 if args.smoke else args.warmup),
        save_total_limit=1, save_only_model=True,
        dataloader_num_workers=args.workers, report_to=[],
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=tr, eval_dataset=va,
        data_collator=Collator(proc), tokenizer=proc.feature_extractor,
        compute_metrics=make_metric(proc),
        # keep eval logits off the CPU: argmax on GPU (30-class vocab is small, but cheap anyway)
        preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(-1),
    )
    ckpt = get_last_checkpoint(args.out) if (args.resume and os.path.isdir(args.out)) else None
    if ckpt:
        print(f"[resume] from {ckpt}", flush=True)
    from manual_training import train_continuously
    train_continuously(trainer, ckpt, proc.save_pretrained)
    trainer.save_model(args.out)
    proc.save_pretrained(args.out)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
