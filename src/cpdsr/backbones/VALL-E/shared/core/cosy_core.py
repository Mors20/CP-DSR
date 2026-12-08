"""CP-DSR release core: shared data / frontend / CosyVoice-loading utilities.

Every surviving symbol below is copied VERBATIM (byte-identical) from
  maskgct_whisper_s2a/train_cosyvoice_xattn_text_token_v7_native_midcross.py  ("v7")
kept symbols: IGNORE_ID, HID, SPEECH_VOCAB, LOWER_CTC_CHARS, LOWER_CTC_C2I,
  LOWER_CTC_BLANK, LOWER_CTC_VOCAB, lower_ctc_ids, resolve_qwen_eos,
  Wav2VecFrontend, V6DS, CosyTokenCache, load_cosy_components, load_rows,
  _unique_rows, select_progress_rows, _safe_sample_tag, _save_progress_manifest,
  loss_acc
plus token_budget_batches_cap appended VERBATIM from maskgct_whisper_s2a/train_ar_warm.py
(so the release trainer needs only this module for its v7/warm imports).

Removed relative to v7: the whole v7 cross-attention trainer (CrossAttention,
QwenXAttnBlock, CosyXAttnAR, verify_official_layer_equivalence, WhisperFrontend,
MemoryAdapter, LowerMemoryCTCHead, make_batch, make_text_batch,
generate_progress_tokens, sample_progress, _decode_progress_text, ctc_loss_cer,
_edit_distance, validate, main, unique_trainable_params, remove_seen_params),
the char text vocab (CHARS/CHAR_EOS/CHAR_TEXT_VOCAB/CHAR_C2I, char_text_ids,
encode_text_ids), NHEAD, and the imports they alone used (argparse, pad_sequence,
checkpoint, path_config, whisper_batch, the train_ar_warm import).
norm_txt is imported from the slim train_ar_text_c0 stub shipped in this directory.
"""

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)

import hashlib
import json
import os
import random
import re
import sys
import time
import logging as pylogging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

import common as C
from train_ar_text_c0 import norm_txt

pylogging.getLogger("numba").setLevel(pylogging.WARNING)

IGNORE_ID = -1
HID = 896
SPEECH_VOCAB = 6561
LOWER_CTC_CHARS = " abcdefghijklmnopqrstuvwxyz'"
LOWER_CTC_C2I = {c: i for i, c in enumerate(LOWER_CTC_CHARS)}
LOWER_CTC_BLANK = len(LOWER_CTC_CHARS)
LOWER_CTC_VOCAB = len(LOWER_CTC_CHARS) + 1


def lower_ctc_ids(text):
    return [LOWER_CTC_C2I[c] for c in str(text).lower() if c in LOWER_CTC_C2I]


def resolve_qwen_eos(config):
    eos = getattr(config, "eos_token_id", None)
    if isinstance(eos, (list, tuple)):
        if not eos:
            raise ValueError("Qwen config has an empty eos_token_id list")
        eos = eos[0]
    if eos is None:
        raise ValueError("Qwen config does not define eos_token_id")
    return int(eos)


class Wav2VecFrontend(nn.Module):
    def __init__(self, ckpt, dev, unfreeze_top=0):
        super().__init__()
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC, AutoModelForCTC

        self.feat_extractor = Wav2Vec2FeatureExtractor.from_pretrained(ckpt)
        self.model = AutoModelForCTC.from_pretrained(ckpt).to(dev)
        # backbone submodule differs by arch: wav2vec2 / wavlm / hubert
        self.backbone = (getattr(self.model, "wav2vec2", None) or getattr(self.model, "wavlm", None) or getattr(self.model, "hubert", None))
        if getattr(self.model, "wav2vec2", None) is not None:
            self._load_pos_conv_compat(ckpt)
        for p in self.model.parameters():
            p.requires_grad = False
        if unfreeze_top > 0:
            for blk in self.model.wav2vec2.encoder.layers[-unfreeze_top:]:
                for p in blk.parameters():
                    p.requires_grad = True
        self.out_dim = int(self.model.config.hidden_size)
        self.unfreeze_top = unfreeze_top

    def _load_pos_conv_compat(self, ckpt):
        path = os.path.join(ckpt, "model.safetensors")
        if not os.path.exists(path):
            return
        try:
            from safetensors.torch import load_file
            sd = load_file(path)
            conv = self.model.wav2vec2.encoder.pos_conv_embed.conv
            gk = "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original0"
            vk = "wav2vec2.encoder.pos_conv_embed.conv.parametrizations.weight.original1"
            if gk in sd and vk in sd and hasattr(conv, "weight_g") and hasattr(conv, "weight_v"):
                conv.weight_g.data.copy_(sd[gk].to(conv.weight_g.device, conv.weight_g.dtype))
                conv.weight_v.data.copy_(sd[vk].to(conv.weight_v.device, conv.weight_v.dtype))
                print("[wav2vec2] loaded pos_conv weight_g/weight_v", flush=True)
        except Exception as e:
            print(f"[wav2vec2] pos_conv compat skipped: {type(e).__name__} {e}", flush=True)

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def state_dict_trainable(self):
        return {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}

    def load_state_dict_trainable(self, sd):
        self.model.load_state_dict(sd, strict=False)

    def encode(self, audios, dev):
        arrays = [np.asarray(a, np.float32) for a in audios]
        po = self.feat_extractor(
            arrays, sampling_rate=16000, return_tensors="pt",
            padding=True, return_attention_mask=True,
        )
        iv = po.input_values.to(dev)
        am = po.attention_mask.to(dev)
        if self.unfreeze_top > 0:
            feat = self.backbone(iv, attention_mask=am).last_hidden_state
        else:
            with torch.no_grad():
                feat = self.backbone(iv, attention_mask=am).last_hidden_state
        nvalids = self.model._get_feat_extract_output_lengths(am.sum(-1)).long().tolist()
        nmax = max(nvalids)
        mem = feat[:, :nmax].contiguous()
        mask = torch.zeros(len(audios), nmax, device=dev)
        for j, nv in enumerate(nvalids):
            mask[j, :nv] = 1.0
        return mem, mask, nvalids


class V6DS(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        src, tgt, txt = self.rows[i]["src"], self.rows[i]["tgt"], self.rows[i]["text"]
        try:
            ya = C.load_resample(src, 16000).astype(np.float32)
        except Exception:
            ya = np.zeros(16000, np.float32)
        if ya.size < 1600:
            ya = np.zeros(16000, np.float32)
        return ya, tgt, txt


class CosyTokenCache:
    def __init__(self, frontend, cache_dir):
        self.frontend = frontend
        self.cache_dir = cache_dir
        self.mem = {}
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

    def text(self, txt):
        ids = self.frontend.tokenizer.encode(txt, allowed_special=self.frontend.allowed_special)
        return [int(i) for i in ids]

    def _key(self, path):
        h = hashlib.sha1(path.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, h + ".npy")

    @torch.no_grad()
    def speech(self, path):
        if path in self.mem:
            return self.mem[path]
        arr = None
        if self.cache_dir:
            cp = self._key(path)
            if os.path.exists(cp):
                try:
                    arr = np.load(cp)
                except (OSError, ValueError, EOFError):
                    # A killed job or transient NFS error may leave a partial file.
                    try:
                        os.remove(cp)
                    except OSError:
                        pass
        if arr is None:
            tok, _ = self.frontend._extract_speech_token(path)
            arr = tok.detach().cpu().numpy().astype(np.int64).reshape(-1)
            arr = arr[(arr >= 0) & (arr < SPEECH_VOCAB)]
            if self.cache_dir:
                cp = self._key(path)
                saved = False
                for attempt in range(5):
                    tmp = cp + f".tmp.{os.getpid()}"
                    try:
                        with open(tmp, "wb") as handle:
                            np.save(handle, arr)
                        os.replace(tmp, cp)
                        saved = True
                        break
                    except OSError as exc:
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
                        if attempt < 4:
                            print(f"[cache] write retry {attempt + 1}/5: {exc}", flush=True)
                            time.sleep(5)
                if not saved:
                    print(f"[cache] warning: continuing without caching {cp}", flush=True)
        out = [int(i) for i in arr.tolist()]
        if len(self.mem) >= 4096:
            self.mem.clear()
        self.mem[path] = out
        return out


def load_cosy_components(model_dir, cosy_root, dev):
    print(f"[cosy-load] begin model_dir={model_dir}", flush=True)
    sys.path.insert(0, cosy_root)
    from hyperpyyaml import load_hyperpyyaml
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.utils.class_utils import get_model_type
    from cosyvoice.cli.model import CosyVoice2Model

    with open(os.path.join(model_dir, "cosyvoice2.yaml"), "r", encoding="utf-8") as f:
        cfg = load_hyperpyyaml(f, overrides={"qwen_pretrain_path": os.path.join(model_dir, "CosyVoice-BlankEN")})
    print("[cosy-load] yaml and Qwen config ready", flush=True)
    assert get_model_type(cfg) == CosyVoice2Model
    print("[cosy-load] initialize frontend ONNX sessions", flush=True)
    frontend = CosyVoiceFrontEnd(
        cfg["get_tokenizer"],
        cfg["feat_extractor"],
        os.path.join(model_dir, "campplus.onnx"),
        os.path.join(model_dir, "speech_tokenizer_v2.onnx"),
        os.path.join(model_dir, "spk2info.pt"),
        cfg["allowed_special"],
    )
    print("[cosy-load] frontend ready", flush=True)
    llm = cfg["llm"]
    print("[cosy-load] read llm.pt", flush=True)
    sd = _cpdsr_checkpoint_load(os.path.join(model_dir, "llm.pt"), map_location="cpu", weights_only=True)
    print("[cosy-load] llm.pt ready; load state dict", flush=True)
    llm.load_state_dict(sd, strict=True)
    print(f"[cosy-load] move LLM to {dev}", flush=True)
    llm.to(dev)
    print("[cosy-load] complete", flush=True)
    del cfg
    return llm, frontend


def load_rows(
    jsonl, tokenizer, min_dur=0.4, limit_rows=0, trust_manifest=False,
    text_case="legacy_upper",
):
    import soundfile as sf

    rows = []
    skipped = 0
    with open(jsonl, encoding="utf-8") as f:
        for ln in f:
            try:
                d = _cpdsr_json_loads(ln)
            except Exception:
                continue
            src, tgt = d["src"], d["tgt"]
            raw_txt = str(d["text"]).strip()
            if text_case == "natural":
                txt = raw_txt
            elif text_case == "lower":
                txt = raw_txt.lower()
            else:
                txt = norm_txt(raw_txt)
            if len(txt) < 1:
                continue
            if not trust_manifest:
                if not (os.path.exists(src) and os.path.exists(tgt)):
                    continue
                try:
                    dur = sf.info(tgt).duration
                except Exception:
                    continue
                if dur < min_dur or dur > 14.0:
                    continue
                seq_est = len(tokenizer.text(txt)) + int(dur * 25) + 3
            else:
                try:
                    # piper_tgt manifests store 50 Hz estimates; CosyVoice is 25 Hz,
                    # so this remains a conservative upper bound.
                    seq_est = int(d.get("seq_est", len(txt) * 8 + 64))
                except Exception:
                    seq_est = len(txt) * 8 + 64
            try:
                tid = tokenizer.text(txt)
            except Exception:
                tid = []
            if len(tid) == 0:
                skipped += 1
                continue
            rows.append({"src": src, "tgt": tgt, "text": txt, "seq_est": max(seq_est, len(tid) + 32)})
            if limit_rows and len(rows) >= limit_rows:
                break
    if skipped:
        print(f"[data] skipped bad_text_token={skipped}", flush=True)
    return rows


def _unique_rows(rows, count, reverse=False):
    chosen, texts = [], set()
    for row in sorted(
        rows,
        key=lambda item: (len(str(item["text"]).split()), len(str(item["text"])), item["src"]),
        reverse=reverse,
    ):
        key = str(row["text"]).strip().lower()
        if key in texts:
            continue
        chosen.append(row)
        texts.add(key)
        if len(chosen) == count:
            break
    return chosen


def select_progress_rows(rows, count=6):
    """Deterministic domain/length-balanced held-out set shared by all runs."""
    torgo = [row for row in rows if "torgo" in row["src"].lower()]
    libri = [row for row in rows if "torgo" not in row["src"].lower()]
    torgo_words = [row for row in torgo if len(str(row["text"]).split()) <= 2]
    torgo_sentences = [row for row in torgo if len(str(row["text"]).split()) >= 5]
    selected = (
        _unique_rows(torgo_words, 2)
        + _unique_rows(torgo_sentences, 1)
        + _unique_rows(torgo_sentences, 1, reverse=True)
        + _unique_rows(libri, 1)
        + _unique_rows(libri, 1, reverse=True)
    )
    seen = {row["src"] for row in selected}
    if len(selected) < count:
        for row in sorted(rows, key=lambda item: item["src"]):
            if row["src"] not in seen:
                selected.append(row)
                seen.add(row["src"])
            if len(selected) == count:
                break
    return selected[:count]


def _safe_sample_tag(index, row):
    stem = os.path.splitext(os.path.basename(row["src"]))[0]
    text = re.sub(r"[^a-z0-9]+", "_", str(row["text"]).lower()).strip("_")[:28]
    domain = "torgo" if "torgo" in row["src"].lower() else "libri"
    return f"{index:02d}_{domain}_{stem}_{text or 'sample'}"


def _save_progress_manifest(path, rows):
    payload = [
        {
            "index": index,
            "tag": _safe_sample_tag(index, row),
            "src": row["src"],
            "tgt": row["tgt"],
            "ref_text": row["text"],
        }
        for index, row in enumerate(rows)
    ]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def loss_acc(model, hidden, text_tgt, speech_tgt, text_weight, speech_weight):
    loss = hidden.sum() * 0.0
    stats = {}
    tm = text_tgt != IGNORE_ID
    sm = speech_tgt != IGNORE_ID
    if tm.any():
        text_logits = model.text_head(hidden[tm])
        text_loss = F.cross_entropy(text_logits.float(), text_tgt[tm])
        text_acc = (text_logits.argmax(-1) == text_tgt[tm]).float().mean()
        loss = loss + text_weight * text_loss
    else:
        text_loss = hidden.sum() * 0.0
        text_acc = torch.tensor(0.0, device=hidden.device)
    if sm.any():
        speech_logits = model.speech_head(hidden[sm])
        speech_loss = F.cross_entropy(speech_logits.float(), speech_tgt[sm])
        speech_acc = (speech_logits.argmax(-1) == speech_tgt[sm]).float().mean()
        loss = loss + speech_weight * speech_loss
    else:
        speech_loss = hidden.sum() * 0.0
        speech_acc = torch.tensor(0.0, device=hidden.device)
    stats["text_loss"] = float(text_loss.detach().cpu())
    stats["speech_loss"] = float(speech_loss.detach().cpu())
    stats["text_acc"] = float(text_acc.detach().cpu())
    stats["speech_acc"] = float(speech_acc.detach().cpu())
    return loss, stats


# ---- appended VERBATIM from maskgct_whisper_s2a/train_ar_warm.py ----
def token_budget_batches_cap(lens, max_tokens, max_bsz, shuffle=True, seed=0):
    """Like token_budget_batches but ALSO caps #samples/batch — whisper encodes every sample at a
    fixed 1500 frames (pad_or_trim), so peak GPU memory scales with batch SIZE, not seq length."""
    idx = sorted(range(len(lens)), key=lambda i: lens[i]); batches, cur, cmax = [], [], 0
    for i in idx:
        L = lens[i]; nmax = max(cmax, L)
        if cur and (nmax * (len(cur) + 1) > max_tokens or len(cur) >= max_bsz):
            batches.append(cur); cur, cmax = [], 0; nmax = L
        cur.append(i); cmax = nmax
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches
