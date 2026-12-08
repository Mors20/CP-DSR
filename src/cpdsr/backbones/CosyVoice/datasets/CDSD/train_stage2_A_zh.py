"""Stage 2 (release): Speech-LLaMA style prefix-concatenation into CosyVoice2's Qwen decoder.

Strictly follows "On Decoder-Only Architecture for Speech-to-Text and LLM Integration"
(Speech-LLaMA), adapted so the decoder still emits CosyVoice [text][speech] tokens and
audio comes from the frozen CosyVoice Flow/HiFT vocoder:

  src wav
    -> stage-1 wav2vec2/WavLM char-CTC frontend  (features[T,1024] + CTC posteriors;
       frozen for config A, top-N unfrozen for config Dpure)
    -> CTC compression  (frame_average | cif ; runtime flag)
    -> audio encoder    (Linear 1024->512, 4x Transformer d512/h8/ffn2048, Linear ->896)
    -> prefix concat:   [audio(T')] [TASK] [speech]   (self-attention, NO cross-attn)
    -> CosyVoice2 Qwen2 decoder with LoRA rank-2 (base frozen); non-causal prefix mask
    -> speech tokens -> Flow/HiFT -> wav

loss = speech_weight*speech_CE (+ GenCTC content loss on the generation-side hidden states,
+ for Dpure: frontend CTC anchor + CIF quantity guard). Every --sample_every steps a fixed
held-out set is free-run to dump pred_text and a decoded wav (reuses the CosyVoice Flow/HiFT
decode path from cosy_core).

Shipping configs: run_A.sh (frozen frontend, frame_average) and run_Dpure.sh (CIF with
context-aware anchor-free alpha head, band_ctc quantity, top-24 frontend unfreeze + CTC 0.5).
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

import argparse, json, os, random, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset

import path_config as P
import common as C
from cosy_core import token_budget_batches_cap
from cosy_core import (
    HID, IGNORE_ID, resolve_qwen_eos,
    CosyTokenCache, load_cosy_components, load_rows, V6DS, select_progress_rows,
    _safe_sample_tag, _save_progress_manifest,
    Wav2VecFrontend, loss_acc,
)
from train_stage1_wavlm_ctc_zh import MandarinWav2Vec2ForCTC


class CDSDMandarinFrontend(nn.Module):
    """CDSD-only loader for the Mandarin wav2vec2 LayerNorm+CTC checkpoint."""
    def __init__(self, ckpt, dev, unfreeze_top=0):
        super().__init__()
        from transformers import Wav2Vec2FeatureExtractor
        self.feat_extractor = Wav2Vec2FeatureExtractor.from_pretrained(ckpt, local_files_only=True)
        self.model = MandarinWav2Vec2ForCTC.from_pretrained(ckpt, local_files_only=True).to(dev)
        self.backbone = self.model.wav2vec2
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        if unfreeze_top:
            for block in self.backbone.encoder.layers[-unfreeze_top:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
        self.out_dim = int(self.model.config.hidden_size)
        self.unfreeze_top = unfreeze_top

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def state_dict_trainable(self):
        return {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}

    def load_state_dict_trainable(self, state):
        self.model.load_state_dict(state, strict=False)


# --------------------------------------------------------------------------------------
# Frontend feature + CTC extraction and Speech-LLaMA compression
# --------------------------------------------------------------------------------------
def encode_feats_ctc_probs(frontend, audios, dev):
    """encode_feats_ctc + per-frame blank posterior (for CJST-style prob compression)."""
    arrays = [np.asarray(a, np.float32) for a in audios]
    po = frontend.feat_extractor(
        arrays, sampling_rate=16000, return_tensors="pt",
        padding=True, return_attention_mask=True,
    )
    iv = po.input_values.to(dev)
    am = po.attention_mask.to(dev)
    feat = frontend.backbone(iv, attention_mask=am).last_hidden_state   # [B,T,1024]
    logits = frontend.model.lm_head(feat)
    ctc_arg = logits.argmax(-1)                                               # [B,T]
    blank = int(frontend.model.config.pad_token_id)
    pblank = logits.softmax(-1)[..., blank]                                   # [B,T]
    nvalids = frontend.model._get_feat_extract_output_lengths(am.sum(-1)).long().tolist()
    return feat, ctc_arg, nvalids, pblank



# === STAGE-B PATCH ===
import re as _re_b
import shutil as _shutil_b
def _dynamic_ctc_ids(text, char2id, blank):
    return [char2id[c] for c in str(text) if c in char2id and char2id[c] != blank]
def frontend_ctc_loss_B(frontend, feat, nvalids, texts, char2id, blank):
    """CTC anchor on the (now trainable) frontend logits vs source text. Keeps content honest
    while the generation loss also flows into the frontend. Text norm matches stage-1
    (lowercase, keep [a-z' ], space -> '|')."""
    import torch.nn.functional as _Fb
    logits = frontend.model.lm_head(feat)                    # [B,T,V]
    logp = logits.log_softmax(-1).transpose(0, 1)            # [T,B,V]
    T = logp.size(0)
    tgts, tlens = [], []
    for t in texts:
        ids = _dynamic_ctc_ids(t, char2id, blank)
        tgts.append(torch.tensor(ids, dtype=torch.long)); tlens.append(len(ids))
    if len(tlens) == 0 or min(tlens) == 0:
        return feat.sum() * 0.0
    tgt = torch.cat(tgts).to(feat.device)
    inl = torch.tensor(nvalids, dtype=torch.long, device=feat.device).clamp(max=T)
    tl = torch.tensor(tlens, dtype=torch.long, device=feat.device)
    # guard: CTC needs input_len >= target_len
    if bool((inl < tl).any()):
        inl = torch.maximum(inl, tl).clamp(max=T)
    return _Fb.ctc_loss(logp, tgt, inl, tl, blank=blank, zero_infinity=True)

# === STAGE-C CIF ===
def cif_compress_one_C(feat_t, pblank_t):
    """Differentiable CIF: alpha=1-p_blank integrated; token n gets the overlap of each
    frame's alpha-interval with [n-1, n]. Vectorized: W[t,n] overlap -> c = (W/denom).T @ H.
    Grad flows to feat_t AND alpha (=> the frontend learns segmentation). feat_t/pblank_t
    already sliced to valid length."""
    import torch as _t
    alpha = (1.0 - pblank_t).clamp(0.0, 1.0)               # [T]
    csum = _t.cumsum(alpha, 0)                             # [T]
    N = int(_t.floor(csum[-1]).item())
    if N < 1:
        return feat_t.mean(0, keepdim=True)               # >=1 token fallback
    lower = csum - alpha                                   # [T]
    ns = _t.arange(1, N + 1, device=feat_t.device, dtype=feat_t.dtype)  # [N]
    up = _t.minimum(csum.unsqueeze(1), ns.unsqueeze(0))            # [T,N]
    lo = _t.maximum(lower.unsqueeze(1), ns.unsqueeze(0) - 1.0)     # [T,N]
    W = (up - lo).clamp(min=0.0)                           # [T,N]
    denom = W.sum(0, keepdim=True).clamp(min=1e-6)         # [1,N]
    return (W / denom).t() @ feat_t                        # [N,D]

def cif_quantity_loss_C(pblank, nvalids, texts, char2id, blank):
    """|sum(alpha) - target_char_count| / target, averaged over the batch. Trains alpha so
    the number of fired tokens matches the char count. Text norm == frontend_ctc_loss_B."""
    import torch as _t
    losses = []
    for b, t in enumerate(texts):
        nv = int(nvalids[b])
        sum_a = (1.0 - pblank[b][:nv]).clamp(0.0, 1.0).sum()
        ntgt = float(len(_dynamic_ctc_ids(t, char2id, blank)))
        if ntgt < 1:
            continue
        losses.append((sum_a - ntgt).abs() / ntgt)
    if not losses:
        return pblank.sum() * 0.0
    return _t.stack(losses).mean()

# === STAGE-D independent alpha head ===
class AlphaHead(nn.Module):
    """D: an INDEPENDENT CIF alpha predictor on (frozen) frontend hidden states.
    alpha = sigmoid(Linear(h)) in (0,1) per frame; we expose it to the rest of the pipeline as
    pblank = 1 - alpha so the whole STAGE-C CIF path (compress_one cif branch + cif_quantity_loss_C)
    is reused UNCHANGED. Because this head is separate from the frontend lm_head, the quantity loss
    trains ONLY this head and never corrupts the CTC content head (the failure mode of stage-C).
    Bias init: sigmoid(bias)=init_rate so the initial fired-token count ~ init_rate*T; the quantity
    loss then pulls sum(alpha) toward the char count."""
    def __init__(self, feat_dim, init_rate=0.18):
        super().__init__()
        self.proj = nn.Linear(feat_dim, 1)
        nn.init.zeros_(self.proj.weight)
        import math as _m
        nn.init.constant_(self.proj.bias, _m.log(init_rate / (1.0 - init_rate)))
    def forward(self, feat):              # feat [B,T,D] -> alpha [B,T]
        return torch.sigmoid(self.proj(feat)).squeeze(-1)
    def compute(self, feat, frontend=None):   # uniform entry point (ignores frontend)
        return self.forward(feat)


class AlphaHeadCtx(nn.Module):
    """D2 (--alpha_ctx): a CONTEXT-AWARE CIF alpha predictor. Per-frame input = [frozen hidden ;
    DETACHED CTC log-posterior] -> a small temporal conv (local context so neighbouring frames can
    'compete' for a fire) -> a residual added on top of logit(1 - p_blank). The final conv is zero-init
    so at start the residual is 0 and alpha == 1 - p_blank (a WARM START from the CTC alignment, unlike
    the bare AlphaHead which learns segmentation from scratch). The CTC posterior is DETACHED, so this
    head never backprops into / corrupts the CTC content head even when the frontend is unfrozen."""
    def __init__(self, feat_dim, vocab, blank, post_dim=64, hidden=256, k=5, use_anchor=True, init_rate=0.18):
        super().__init__()
        self.blank = int(blank)
        self.use_anchor = bool(use_anchor)
        self.post_proj = nn.Linear(vocab, post_dim)
        pad = k // 2
        self.conv1 = nn.Conv1d(feat_dim + post_dim, hidden, k, padding=pad)
        self.conv2 = nn.Conv1d(hidden, 1, k, padding=pad)
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)   # residual == 0 at init
        import math as _m
        self.bias0 = float(_m.log(init_rate / (1.0 - init_rate)))            # no-anchor start rate
    def forward(self, feat, ctc_logits):      # feat [B,T,D], ctc_logits [B,T,V] -> alpha [B,T]
        logits = ctc_logits.detach()
        post = torch.log_softmax(logits, dim=-1)                       # [B,T,V] detached feature
        p = self.post_proj(post)                                       # [B,T,post_dim]
        x = torch.cat([feat, p], dim=-1).transpose(1, 2)              # [B, D+post_dim, T]
        r = torch.relu(self.conv1(x))
        r = self.conv2(r).squeeze(1)                                   # [B,T] residual logit (0 at init)
        if self.use_anchor:
            pblank = torch.softmax(logits, dim=-1)[..., self.blank]    # [B,T] detached
            warm = torch.logit((1.0 - pblank).clamp(1e-4, 1.0 - 1e-4)) # logit(1-blank) warm anchor
            return torch.sigmoid(warm + r)                             # init r=0 -> alpha = 1-blank
        return torch.sigmoid(r + self.bias0)                           # pure input-driven (Dpure)
    def compute(self, feat, frontend):        # recompute CTC logits from the (frozen/anchored) lm_head
        return self.forward(feat, frontend.model.lm_head(feat))


def ctc_run_count_D(ctc_arg_t, n_valid, blank):
    """Chars the CTC actually HEARS: number of non-blank argmax runs (== frame_average's token
    count). The acoustic-evidence count, as opposed to the ground-truth text length."""
    lab = ctc_arg_t[:n_valid].tolist()
    n = 0; prev = None
    for l in lab:
        if l != prev and l != blank:
            n += 1
        prev = l
    return n


def cif_quantity_band_D(pblank, ctc_arg, nvalids, blank, lo=0.5, hi=2.0):
    """Dead-band ACOUSTIC quantity (Dpure): zero penalty while Sum(alpha) is within [lo,hi]*N_ctc
    (N_ctc = CTC-heard char count). Only guards the two degenerate attractors: collapse
    (Sum(alpha)<1 -> mean-pool fallback where alpha gets NO gradient) and inflation (fire-every-
    frame, which teacher-forcing CE favours). Inside the band the segmentation granularity is free."""
    import torch as _t
    losses = []
    for b in range(pblank.shape[0]):
        nv = int(nvalids[b])
        sum_a = (1.0 - pblank[b][:nv]).clamp(0.0, 1.0).sum()
        n = float(max(1, ctc_run_count_D(ctc_arg[b], nv, blank)))
        losses.append(_t.relu(lo * n - sum_a) / n + _t.relu(sum_a - hi * n) / n)
    if not losses:
        return pblank.sum() * 0.0
    return _t.stack(losses).mean()


def compress_one(
    feat_t,
    ctc_arg_t,
    n_valid,
    blank,
    mode,
    pblank_t=None,
    blank_prob_threshold=0.95,
):
    """feat_t [T,1024], ctc_arg_t [T] -> compressed [T',1024] (>=1 frame).
    Modes: frame_average (Speech-LLaMA: same-argmax runs averaged, blank runs dropped)."""
    feat_t = feat_t[:n_valid]
    lab = ctc_arg_t[:n_valid]
    if mode == "cif" and pblank_t is not None:
        return cif_compress_one_C(feat_t, pblank_t[:n_valid])
    if mode == "blank_prob":
        if pblank_t is None:
            raise ValueError("blank_prob compression requires pblank_t")
        keep = pblank_t[:n_valid] <= float(blank_prob_threshold)
        out = feat_t[keep]
        return out if out.shape[0] else feat_t.mean(0, keepdim=True)
    # frame_average: collapse runs of identical argmax, average, drop blank runs
    labels = lab.tolist()
    vecs = []
    start = 0
    T = len(labels)
    for i in range(1, T + 1):
        if i == T or labels[i] != labels[start]:
            if labels[start] != blank:
                vecs.append(feat_t[start:i].mean(0))
            start = i
    out = torch.stack(vecs, 0) if vecs else feat_t.mean(0, keepdim=True)
    if out.shape[0] == 0:
        out = feat_t.mean(0, keepdim=True)   # CJST "empty fallback"
    return out


def compress_batch(
    feat,
    ctc_arg,
    nvalids,
    blank,
    mode,
    pblank=None,
    blank_prob_threshold=0.95,
):
    return [
        compress_one(feat[b], ctc_arg[b], nvalids[b], blank, mode,
                     pblank_t=(pblank[b] if pblank is not None else None),
                     blank_prob_threshold=blank_prob_threshold)
        for b in range(feat.shape[0])
    ]


# --------------------------------------------------------------------------------------
# Speech-LLaMA audio encoder (the trainable connector)
# --------------------------------------------------------------------------------------
class AudioEncoder(nn.Module):
    def __init__(self, in_dim=1024, d=512, nlayers=4, nhead=8, ffn=2048,
                 out_dim=HID, dropout=0.1, max_len=4096):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=nhead, dim_feedforward=ffn, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.out_proj = nn.Linear(d, out_dim)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x, key_padding_mask):
        h = self.in_proj(x)
        h = h + self.pe[: h.shape[1]].unsqueeze(0).to(h.dtype)
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        return self.out_proj(h)

    def encode_list(self, feats, dev):
        """feats: list of [T_i,1024] -> list of prefix embeds [T_i,896]."""
        lens = [f.shape[0] for f in feats]
        maxlen = max(lens)
        x = torch.zeros(len(feats), maxlen, feats[0].shape[1], device=dev)
        kpm = torch.ones(len(feats), maxlen, dtype=torch.bool, device=dev)
        for i, f in enumerate(feats):
            x[i, : lens[i]] = f
            kpm[i, : lens[i]] = False
        y = self.forward(x, kpm)
        return [y[i, : lens[i]] for i in range(len(feats))], lens


# --------------------------------------------------------------------------------------
# Minimal LoRA (rank r) wrapper -> faithful to Speech-LLaMA's LoRA adaptation
# --------------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=2, alpha=8, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Linear(base.in_features, r, bias=False)
        self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(self.drop(x))) * self.scale


def inject_lora(layers, r, alpha, dropout, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    adapters = []
    for layer in layers:
        attn = layer.self_attn
        for name in targets:
            base = getattr(attn, name)
            if not isinstance(base, nn.Linear):
                continue
            lora = LoRALinear(base, r, alpha, dropout)
            setattr(attn, name, lora)
            adapters.append(lora)
    return adapters


# --------------------------------------------------------------------------------------
# GenCTC: auxiliary CTC content head on the GENERATION-side hidden states.
# Forces the decoder hidden states that produce speech tokens to remain decodable to the
# source character sequence -> regularizes the generator to preserve content (closes the
# measured recon-vs-content gap). Discarded at inference.
# --------------------------------------------------------------------------------------
class GenCTCHead(nn.Module):
    def __init__(self, dim, vocab_size):
        super().__init__()
        self.proj = nn.Linear(dim, vocab_size)

    def forward(self, h):
        return self.proj(h)


def gen_ctc_loss(head, hidden, speech_tgt, texts, char2id, blank):
    """CTC over the speech-region decoder hidden states (speech_tgt != IGNORE) vs source chars."""
    dev = hidden.device
    sp = speech_tgt != IGNORE_ID
    seqs, tgts, in_lens = [], [], []
    for b in range(hidden.shape[0]):
        idx = sp[b].nonzero(as_tuple=False).flatten()
        ids = _dynamic_ctc_ids(texts[b], char2id, blank)
        if idx.numel() < 1 or len(ids) < 1 or int(idx.numel()) < len(ids):
            continue
        seqs.append(hidden[b, idx])
        tgts.append(ids)
        in_lens.append(int(idx.numel()))
    if not seqs:
        return hidden.sum() * 0.0
    padded = pad_sequence(seqs, batch_first=True)            # [K, Tmax, D]
    log_probs = head(padded).float().log_softmax(-1).transpose(0, 1)  # [Tmax, K, vocab]
    input_lengths = torch.tensor(in_lens, dtype=torch.long, device=dev)
    target_lengths = torch.tensor([len(t) for t in tgts], dtype=torch.long, device=dev)
    targets = torch.tensor([x for t in tgts for x in t], dtype=torch.long, device=dev)
    return F.ctc_loss(log_probs, targets, input_lengths, target_lengths,
                      blank=blank, reduction="mean", zero_infinity=True)


# --------------------------------------------------------------------------------------
# Prefix-concat decoder over the native Qwen2 layers (base frozen + LoRA, or full fine-tune)
# --------------------------------------------------------------------------------------
class CosyPrefixAR(nn.Module):
    def __init__(self, cosy_lm, lora_r=2, lora_alpha=8, lora_dropout=0.0,
                 grad_ckpt=True, prefix_noncausal=True,
                 train_text_head=False, train_speech_head=False, train_special=True,
                 full_ft=False):
        super().__init__()
        self.speech_token_size = int(cosy_lm.speech_token_size)
        self.eos_token = int(cosy_lm.eos_token)
        self.stop_token_ids = list(getattr(cosy_lm, "stop_token_ids", [self.eos_token]))
        self.sampling = getattr(cosy_lm, "sampling", None)
        self.text_eos_token = resolve_qwen_eos(cosy_lm.llm.model.config)
        self.text_embedding = cosy_lm.llm.model.model.embed_tokens
        self.text_head = cosy_lm.llm.model.lm_head
        self.speech_embedding = cosy_lm.speech_embedding
        self.special_embedding = cosy_lm.llm_embedding
        source_layers = cosy_lm.llm.model.model.layers
        self.norm = cosy_lm.llm.model.model.norm
        self.speech_head = cosy_lm.llm_decoder
        self.grad_ckpt = grad_ckpt
        self.prefix_noncausal = bool(prefix_noncausal)

        self.cross_layer_numbers = []
        self.layers = source_layers
        qwen_layers_for_lora = self.layers

        self.full_ft = bool(full_ft)
        for p in self.parameters():
            p.requires_grad = False
        if self.full_ft:
            # Full supervised fine-tune: unfreeze the whole Qwen decoder + final norm, no LoRA.
            self.lora = []
            for lyr in qwen_layers_for_lora:
                for p in lyr.parameters():
                    p.requires_grad = True
            for p in self.norm.parameters():
                p.requires_grad = True
            train_speech_head = True            # give the generator full capacity
        else:
            self.lora = inject_lora(qwen_layers_for_lora, lora_r, lora_alpha, lora_dropout)
        for p in self.speech_head.parameters():
            p.requires_grad = bool(train_speech_head)
        for p in self.text_head.parameters():
            p.requires_grad = bool(train_text_head)
        for p in self.special_embedding.parameters():
            p.requires_grad = bool(train_special)

    def trainable_state_dict(self):
        return {k: p.detach().cpu() for k, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, sd, expand_lora_scale=1.0):
        current = self.state_dict()
        adapted = {}
        expanded = []
        skipped = []
        for name, value in sd.items():
            if name not in current:
                skipped.append(name)
                continue
            target = current[name]
            if value.shape == target.shape:
                adapted[name] = value
                continue
            # Permit a lower-rank initializer to seed a wider LoRA adapter.
            # The extra rank dimensions retain their fresh A / zero-B init.
            if name.endswith(".A.weight") and value.ndim == 2 and value.shape[1] == target.shape[1] and value.shape[0] < target.shape[0]:
                widened = target.clone()
                widened[: value.shape[0]] = value
                adapted[name] = widened
                expanded.append(name)
            elif name.endswith(".B.weight") and value.ndim == 2 and value.shape[0] == target.shape[0] and value.shape[1] < target.shape[1]:
                widened = target.clone()
                widened[:, : value.shape[1]] = value * float(expand_lora_scale)
                adapted[name] = widened
                expanded.append(name)
            else:
                skipped.append(name)
        self.load_state_dict(adapted, strict=False)
        if expanded:
            print(f"[init] expanded {len(expanded)} lower-rank LoRA tensors", flush=True)
        if skipped:
            print(f"[init] skipped {len(skipped)} incompatible trainable tensors", flush=True)

    def build_mask(self, prefix_lens, valid_lens, N, dev, dtype):
        B = len(prefix_lens)
        neg = torch.finfo(dtype).min
        mask = torch.full((B, 1, N, N), neg, dtype=dtype, device=dev)
        ar = torch.arange(N, device=dev)
        for b in range(B):
            Pf = int(prefix_lens[b])
            Vd = int(valid_lens[b])
            i = ar.unsqueeze(1)
            j = ar.unsqueeze(0)
            if self.prefix_noncausal:
                allow = torch.where(i < Pf, j < Pf, j <= i)
            else:
                allow = j <= i
            allow = allow & (j < Vd)
            pad = ar >= Vd
            if pad.any():
                allow = allow.clone()
                allow[pad] = False
                allow[ar[pad], ar[pad]] = True
            mask[b, 0][allow] = 0.0
        return mask

    def forward_hidden(self, input_embeds, prefix_lens, valid_lens, mem=None, mem_valid=None):
        B, N, _ = input_embeds.shape
        dev = input_embeds.device
        pos_ids = torch.arange(N, device=dev).unsqueeze(0).expand(B, -1)
        cache_pos = torch.arange(N, device=dev)
        mask = self.build_mask(prefix_lens, valid_lens, N, dev, input_embeds.dtype)
        x = input_embeds
        for layer in self.layers:
            if self.grad_ckpt and self.training:
                x = checkpoint(_run_layer, layer, x, mask, pos_ids, cache_pos, use_reentrant=False)
            else:
                x = _run_layer(layer, x, mask, pos_ids, cache_pos)
        return self.norm(x)


def _run_layer(layer, x, mask, pos_ids, cache_pos):
    return layer(
        x, attention_mask=mask, position_ids=pos_ids, past_key_value=None,
        output_attentions=False, use_cache=False, cache_position=cache_pos,
    )[0]


# --------------------------------------------------------------------------------------
# Batch construction: [audio prefix][TASK][speech]   (pure prefix->speech; no text stream)
# The audio prefix replaces CosyVoice's text conditioning; the decoder only emits speech
# tokens. TASK marks the start of speech generation (CosyVoice's native task marker).
# --------------------------------------------------------------------------------------
def make_prefix_batch(model, prefix_embeds, speech_ids, dev, text_ids=None):
    """text_ids=None -> [prefix][TASK][speech]; else -> [prefix][SOS][text][TASK][speech]."""
    sos = model.special_embedding.weight[0].reshape(1, -1)
    task = model.special_embedding.weight[1].reshape(1, -1)
    embeds, prefix_lens, valid_lens, text_tgts, speech_tgts = [], [], [], [], []
    for k, (pf, s) in enumerate(zip(prefix_embeds, speech_ids)):
        s = [int(x) for x in s if 0 <= int(x) < model.speech_token_size] or [model.eos_token]
        Pf = pf.shape[0]
        ss = torch.tensor(s, dtype=torch.long, device=dev)
        if text_ids is not None:
            t = [int(x) for x in text_ids[k]] or [0]
            tt = torch.tensor(t, dtype=torch.long, device=dev)
            e = torch.cat([pf, sos, model.text_embedding(tt), task, model.speech_embedding(ss)], dim=0)
        else:
            e = torch.cat([pf, task, model.speech_embedding(ss)], dim=0)
        L = e.shape[0]
        text_t = torch.full((L,), IGNORE_ID, dtype=torch.long, device=dev)
        speech_t = torch.full((L,), IGNORE_ID, dtype=torch.long, device=dev)
        if text_ids is not None:
            # SOS@Pf predicts t[0]; last text emb predicts text EOS; TASK predicts s[0].
            text_t[Pf: Pf + len(t) + 1] = torch.tensor(t + [model.text_eos_token], dtype=torch.long, device=dev)
            speech_t[Pf + 1 + len(t):] = torch.tensor(s + [model.eos_token], dtype=torch.long, device=dev)
        else:
            speech_t[Pf:] = torch.tensor(s + [model.eos_token], dtype=torch.long, device=dev)
        embeds.append(e)
        prefix_lens.append(Pf)
        valid_lens.append(L)
        text_tgts.append(text_t)
        speech_tgts.append(speech_t)
    emb = pad_sequence(embeds, batch_first=True, padding_value=0.0)
    text_tgt = pad_sequence(text_tgts, batch_first=True, padding_value=IGNORE_ID)
    speech_tgt = pad_sequence(speech_tgts, batch_first=True, padding_value=IGNORE_ID)
    return emb, prefix_lens, valid_lens, text_tgt, speech_tgt


# --------------------------------------------------------------------------------------
# Free-running generation (prefix-aware) for the in-loop samples
# --------------------------------------------------------------------------------------
def ctc_greedy_text(ctc_arg_t, n_valid, id2char, blank):
    """Greedy CTC decode of the frozen frontend over the source wav (monitoring only)."""
    ids = ctc_arg_t[:n_valid].tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            ch = id2char.get(int(i), "")
            out.append(" " if ch == "|" else ch)
        prev = i
    return "".join(out).strip()


@torch.no_grad()
def generate_prefix_tokens(model, audio_enc, frontend, audio, dev, blank, mode, id2char,
                           max_speech, min_speech=0, speech_sampling=25,
                           alpha_head=None):
    feat, ctc_arg, nvalids, pblank = encode_feats_ctc_probs(frontend, [audio], dev)
    if alpha_head is not None:
        pblank = 1.0 - alpha_head.compute(feat, frontend)      # D: independent alpha -> reuse cif via pblank=1-alpha
    ctc_text = ctc_greedy_text(ctc_arg[0], nvalids[0], id2char, blank)
    comp = compress_batch(feat, ctc_arg, nvalids, blank, mode, pblank=pblank)
    mem = mem_valid = None
    prefix, _ = audio_enc.encode_list(comp, dev)
    pf = prefix[0].unsqueeze(0)                                   # [1,P,896]
    Pf = pf.shape[1]
    sos = model.special_embedding.weight[0].reshape(1, 1, -1)
    task = model.special_embedding.weight[1].reshape(1, 1, -1)

    def fwd(pieces):
        emb = torch.cat(pieces, dim=1)
        return model.forward_hidden(emb, [Pf], [emb.shape[1]], mem=mem, mem_valid=mem_valid)

    pieces = [pf, task]
    speech_ids = []
    stop_ids = set(int(x) for x in model.stop_token_ids)
    for _ in range(max_speech):
        hidden = fwd(pieces)
        log_probs = model.speech_head(hidden[:, -1]).float().log_softmax(-1).squeeze(0)
        if len(speech_ids) < min_speech:
            for token in stop_ids:
                if 0 <= token < log_probs.numel():
                    log_probs[token] = -float("inf")
        if speech_sampling > 1 and model.sampling is not None:
            token = int(model.sampling(log_probs, speech_ids, speech_sampling))
        else:
            token = int(log_probs.argmax(-1).item())
        if token in stop_ids or token >= model.speech_token_size:
            break
        speech_ids.append(token)
        pieces.append(model.speech_embedding(torch.tensor([[token]], device=dev)))
    return ctc_text, speech_ids


def sample_progress(step, rows, model, audio_enc, frontend, token_cache, args, dev,
                    blank, id2char, flow_holder, alpha_head=None):
    sample_dir = os.path.join(args.out, "progress_samples", f"step_{step:06d}")
    os.makedirs(sample_dir, exist_ok=True)
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()
    model_was = model.training
    enc_was = audio_enc.training
    model.eval()
    audio_enc.eval()
    records = []
    resume_samples = getattr(args, "resume_samples", False)
    saved_records = {}
    if resume_samples:
        records_path = os.path.join(sample_dir, "samples.jsonl")
        if os.path.isfile(records_path):
            with open(records_path, encoding="utf-8") as handle:
                for line in handle:
                    record = _cpdsr_json_loads(line)
                    saved_records[record["index"]] = record
        import soundfile as sf
    try:
        for index, row in enumerate(rows):
            seed = 73000 + index
            random.seed(seed); np.random.seed(seed)
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            tag = _safe_sample_tag(index, row)
            record = {"step": step, "index": index, "tag": tag, "src": row["src"],
                      "tgt": row["tgt"], "ref_text": row["text"]}
            record_path = os.path.join(sample_dir, tag + ".resume.json")
            if resume_samples:
                previous = saved_records.get(index)
                if os.path.isfile(record_path):
                    with open(record_path, encoding="utf-8") as handle:
                        previous = _cpdsr_json_load(handle)
                if previous and all(previous.get(k) == record[k] for k in record):
                    try:
                        if not previous.get("error") and sf.info(previous["pred_wav"]).frames > 0:
                            records.append(previous)
                            continue
                    except (OSError, RuntimeError, KeyError):
                        pass
            try:
                audio = C.load_resample(row["src"], 16000).astype(np.float32)
                reference_speech = token_cache.speech(row["tgt"])
                max_speech = min(args.sample_max_speech,
                                 max(40, int(len(reference_speech) * 1.7 + 40)))
                min_speech = min(max_speech - 1,
                                 max(1, len(token_cache.text(row["text"])) * 2))
                ctc_text, speech_ids = generate_prefix_tokens(
                    model, audio_enc, frontend, audio, dev, blank, args.compress, id2char,
                    max_speech, min_speech, speech_sampling=args.sample_speech_topk,
                    alpha_head=alpha_head,
                )
                record.update({
                    "pred_text_ctc": ctc_text,        # frontend CTC transcription of source
                    "pred_speech_len": len(speech_ids),
                    "ref_speech_len": len(reference_speech),
                })
                if speech_ids:
                    if flow_holder.get("cosy") is None:
                        from cosy_decode import load_cosy_full
                        flow_holder["cosy"] = load_cosy_full(args.cosy_model, args.cosy_root)
                        flow_holder["cosy"].model.llm = None
                    cosy = flow_holder["cosy"]
                    for name in ("flow", "hift"):
                        module = getattr(cosy.model, name, None)
                        if module is not None:
                            module.to(dev)
                    from cosy_decode import decode_tokens
                    audio_path = os.path.join(sample_dir, tag + "_pred.wav")
                    decode_tokens(cosy, speech_ids, row["tgt"], audio_path)
                    record["pred_wav"] = audio_path
            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"
                print(f"[sample-error] step={step} tag={tag} {record['error']}", flush=True)
            records.append(record)
            if resume_samples:
                with open(record_path + ".tmp", "w", encoding="utf-8") as handle:
                    json.dump(record, handle, ensure_ascii=False)
                os.replace(record_path + ".tmp", record_path)
                if (index + 1) % 100 == 0:
                    print(f"[resume-progress] step={step} completed={index + 1}/{len(rows)}", flush=True)
        with open(os.path.join(sample_dir, "samples.jsonl"), "w", encoding="utf-8") as h:
            for record in records:
                h.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[samples] step={step} n={len(records)} dir={sample_dir}", flush=True)
    finally:
        cosy = flow_holder.get("cosy")
        if cosy is not None:
            for name in ("flow", "hift"):
                module = getattr(cosy.model, name, None)
                if module is not None:
                    module.to("cpu")
        torch.cuda.empty_cache()
        random.setstate(py_state); np.random.set_state(np_state)
        torch.set_rng_state(cpu_state); torch.cuda.set_rng_state_all(cuda_state)
        model.train(model_was); audio_enc.train(enc_was)


@torch.no_grad()
def validate(model, audio_enc, frontend, tok, ds, batches, dev, blank, args,
             alpha_head=None):
    model.eval(); audio_enc.eval()
    sums = {"loss": 0.0, "text_loss": 0.0, "speech_loss": 0.0,
            "text_acc": 0.0, "speech_acc": 0.0}
    n = 0
    for bidx in batches:
        items = [ds[i] for i in bidx]
        ya = [it[0] for it in items]
        sids = [tok.speech(it[1]) for it in items]
        tids = None
        feat, ctc_arg, nvalids, pblank = encode_feats_ctc_probs(frontend, ya, dev)
        if alpha_head is not None:
            pblank = 1.0 - alpha_head.compute(feat, frontend)      # D: independent alpha -> reuse cif via pblank=1-alpha
        comp = compress_batch(feat, ctc_arg, nvalids, blank, args.compress,
                              pblank=pblank)
        mem896 = mem_valid = None
        prefix, _ = audio_enc.encode_list(comp, dev)
        emb, plens, vlens, text_tgt, speech_tgt = make_prefix_batch(model, prefix, sids, dev, text_ids=tids)
        hidden = model.forward_hidden(emb, plens, vlens, mem=mem896, mem_valid=mem_valid)
        active_tw = 0.0
        loss, st = loss_acc(model, hidden, text_tgt, speech_tgt, active_tw, args.speech_weight)
        sums["loss"] += float(loss.detach().cpu())
        for k in st:
            sums[k] += st[k]
        n += 1
    model.train(); audio_enc.train()
    return {k: v / max(n, 1) for k, v in sums.items()}



def ddp_sync_grads(params, world, bucket_cap_numel=25_000_000):
    """Coalesce gradient all-reduce into large buckets to avoid per-parameter NCCL overhead."""
    bucket = []
    n = 0
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p, memory_format=torch.preserve_format)
        bucket.append(p.grad)
        n += p.grad.numel()
        if n >= bucket_cap_numel:
            dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
            for g in bucket:
                g.div_(world)
            bucket = []
            n = 0
    if bucket:
        dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
        for g in bucket:
            g.div_(world)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cosy_root", default=_cpdsr_path('CosyVoice'))
    ap.add_argument("--cosy_model", default=os.path.join(P.DATA_ROOT, "pretrained_models", "CosyVoice2-0.5B"))
    ap.add_argument("--w2v_ckpt", default=os.path.join(P.DATA_ROOT, "ckpt_w2vctc_stage1"))
    ap.add_argument("--out", default=os.path.join(P.DATA_ROOT, "ckpt_cosyvoice_prefix_speechllama"))
    ap.add_argument("--manifest", default=os.path.join(P.DATA_ROOT, "piper_tgt", "pairs_train_os_filt04.jsonl"))
    ap.add_argument("--val_manifest", default=os.path.join(P.DATA_ROOT, "piper_tgt", "pairs_val_filt04.jsonl"))
    ap.add_argument("--token_cache", default=os.path.join(P.DATA_ROOT, "cosyvoice_token_cache_v6"))
    ap.add_argument("--compress", choices=["frame_average", "cif"], default="frame_average")
    ap.add_argument("--quantity_weight", type=float, default=0.0, help="C: CIF quantity loss weight (sum(alpha) vs char count)")
    ap.add_argument("--prefix_causal", action="store_true", help="use causal prefix instead of paper's non-causal")
    ap.add_argument("--lora_r", type=int, default=2)
    ap.add_argument("--lora_alpha", type=int, default=8)
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    ap.add_argument("--full_ft", action="store_true", help="full fine-tune Qwen (no LoRA) for capacity")
    ap.add_argument("--gen_ctc_weight", type=float, default=0.3, help="GenCTC content loss weight (0 disables)")
    ap.add_argument("--gen_ctc_ramp_steps", type=int, default=1000)
    ap.add_argument("--lr_qwen", type=float, default=1e-5, help="lr for full-FT Qwen backbone")
    ap.add_argument("--lr_speech_head", type=float, default=1e-4)
    ap.add_argument("--lr_gctc", type=float, default=1e-3)
    ap.add_argument("--lr_text_head", type=float, default=1e-5)
    ap.add_argument("--frontend", choices=["wav2vec", "whisper"], default="wav2vec",
                    help="prefix frontend; must stay wav2vec (soft prefix == best prefix-only model)")
    ap.add_argument("--audio_layers", type=int, default=4)
    ap.add_argument("--audio_dim", type=int, default=512)
    ap.add_argument("--audio_heads", type=int, default=8)
    ap.add_argument("--audio_ffn", type=int, default=2048)
    ap.add_argument("--train_text_head", action="store_true")
    ap.add_argument("--train_speech_head", action="store_true")
    ap.add_argument("--min_dur", type=float, default=0.4)
    ap.add_argument("--max_tokens", type=int, default=6000)
    ap.add_argument("--max_bsz", type=int, default=12)
    ap.add_argument("--lr_lora", type=float, default=2e-4)
    ap.add_argument("--lr_audio", type=float, default=2e-4)
    ap.add_argument("--lr_special", type=float, default=1e-4)
    ap.add_argument("--text_weight", type=float, default=0.3)
    ap.add_argument("--speech_weight", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--sample_every", type=int, default=500)
    ap.add_argument("--sample_count", type=int, default=6)
    ap.add_argument("--sample_max_speech", type=int, default=560)
    ap.add_argument("--sample_speech_topk", type=int, default=25)
    ap.add_argument("--milestone_every", type=int, default=10000)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--limit_rows", type=int, default=0)
    ap.add_argument("--trust_manifest", action="store_true")
    ap.add_argument("--text_case", choices=["legacy_upper", "natural", "lower"], default="lower")
    ap.add_argument("--unfreeze_frontend", type=int, default=0, help="B: unfreeze top-N WavLM encoder layers + lm_head (0=A/frozen)")
    ap.add_argument("--alpha_head", type=int, default=0, help="D: use an INDEPENDENT CIF alpha head on the frozen frontend (needs --compress cif; 1=on)")
    ap.add_argument("--lr_alpha", type=float, default=1e-3, help="D: lr for the independent alpha head")
    ap.add_argument("--alpha_ctx", type=int, default=0, help="D2: context-aware alpha head ([hidden;detached CTC log-post]+conv, warm-start 1-blank); needs --alpha_head 1")
    ap.add_argument("--alpha_anchor", type=int, default=1, help="D2: 1=residual on logit(1-blank) warm anchor; 0=pure input-driven alpha (Dpure)")
    ap.add_argument("--quantity_mode", choices=["l1_gt", "band_ctc"], default="l1_gt", help="cif quantity: l1_gt=|sum(a)-GT chars|; band_ctc=dead-band around CTC-heard count (Dpure)")
    ap.add_argument("--frontend_ctc_weight", type=float, default=0.0, help="B: CTC anchor loss weight on unfrozen frontend")
    ap.add_argument("--lr_frontend", type=float, default=1e-5, help="B: lr for unfrozen frontend params")
    ap.add_argument("--frontend_warmup", type=int, default=0, help="B: extra gentle warmup steps for the frontend lr (0=off)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--reset_init_optimizer", action="store_true",
                    help="Do not import optimizer moments from a cross-output --init_ckpt; true last.pt resumes still restore them.")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no_save", action="store_true")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    ddp = world > 1
    if ddp:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        dev = f"cuda:{local_rank}"
    else:
        dev = "cuda"
    is_main = rank == 0
    if is_main:
        os.makedirs(args.out, exist_ok=True)
    if ddp:
        dist.barrier()
    random.seed(0); torch.manual_seed(0)

    cosy_lm, cosy_frontend = load_cosy_components(args.cosy_model, args.cosy_root, dev)
    tok = CosyTokenCache(cosy_frontend, args.token_cache)
    rows = load_rows(args.manifest, tok, args.min_dur, args.limit_rows, args.trust_manifest, text_case=args.text_case)
    vrows = load_rows(args.val_manifest, tok, args.min_dur, 64 if args.smoke else 0, args.trust_manifest, text_case=args.text_case)
    random.Random(0).shuffle(rows)
    if args.smoke:
        rows = rows[:24]; vrows = vrows[:8]
        args.steps = 4; args.eval_every = 2; args.sample_every = 2
        args.sample_count = min(args.sample_count, 2); args.log_every = 1; args.warmup = 2

    tr_ds, va_ds = V6DS(rows), V6DS(vrows)
    tr_lens = [r["seq_est"] for r in rows]
    va_b = token_budget_batches_cap([r["seq_est"] for r in vrows], args.max_tokens, args.max_bsz, shuffle=False)
    progress_rows = select_progress_rows(vrows, args.sample_count) if args.sample_every > 0 else []
    if progress_rows and is_main:
        os.makedirs(os.path.join(args.out, "progress_samples"), exist_ok=True)
        _save_progress_manifest(os.path.join(args.out, "progress_samples", "sample_set.json"), progress_rows)
    print(f"[rank {rank}/{world}] [data] train={len(rows)} valid={len(vrows)} compress={args.compress}", flush=True)

    # PREFIX frontend is ALWAYS the wav2vec stage-1 CTC model; the soft prefix (its CTC argmax ->
    # frame_average -> audio encoder) is byte-for-byte the best prefix-only recipe.
    assert args.frontend == "wav2vec", "prefix frontend must be wav2vec"
    frontend = CDSDMandarinFrontend(args.w2v_ckpt, dev, unfreeze_top=0)
    blank = int(frontend.model.config.pad_token_id)
    with open(os.path.join(args.w2v_ckpt, "vocab.json"), encoding="utf-8") as _vf:
        id2char = {int(v): k for k, v in _cpdsr_json_load(_vf).items()}
    char2id_B = {c: i for i, c in id2char.items()}
    if args.unfreeze_frontend > 0:
        for _blk in frontend.backbone.encoder.layers[-args.unfreeze_frontend:]:
            for _p in _blk.parameters():
                _p.requires_grad = True
        for _p in frontend.model.lm_head.parameters():
            _p.requires_grad = True
        frontend.model.train()
        try:
            frontend.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            print("[STAGE-B] gradient checkpointing ON (use_reentrant=False)", flush=True)
        except TypeError:
            frontend.model.gradient_checkpointing_enable()
            print("[STAGE-B] gradient checkpointing ON (legacy)", flush=True)
        _ntr = sum(p.numel() for p in frontend.trainable_parameters()) / 1e6
        print(f"[STAGE-B] unfroze top-{args.unfreeze_frontend} frontend layers + lm_head; "
              f"frontend_trainable={_ntr:.1f}M ctc_w={args.frontend_ctc_weight} lr={args.lr_frontend}", flush=True)
    audio_enc = AudioEncoder(frontend.out_dim, args.audio_dim, args.audio_layers,
                             args.audio_heads, args.audio_ffn, HID).to(dev)
    if args.alpha_head and args.alpha_ctx:
        _vocab = int(frontend.model.config.vocab_size)
        alpha_head = AlphaHeadCtx(frontend.out_dim, _vocab, blank, use_anchor=bool(args.alpha_anchor)).to(dev)
    elif args.alpha_head:
        alpha_head = AlphaHead(frontend.out_dim).to(dev)
    else:
        alpha_head = None
    if alpha_head is not None:
        assert args.compress == "cif", "--alpha_head (D) requires --compress cif"
        _fr = f"UNFROZEN top-{args.unfreeze_frontend}" if args.unfreeze_frontend > 0 else "FROZEN"
        _an = "anchor=1-blank" if (not args.alpha_ctx or args.alpha_anchor) else "anchor=NONE(pure)"
        print(f"[STAGE-D] independent alpha head (feat_dim={frontend.out_dim}); frontend {_fr}; {_an}; "
              f"qmode={args.quantity_mode} lr_alpha={args.lr_alpha} quantity_w={args.quantity_weight} frontend_ctc_w={args.frontend_ctc_weight}", flush=True)
    model = CosyPrefixAR(
        cosy_lm, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        grad_ckpt=True, prefix_noncausal=not args.prefix_causal,
        train_text_head=args.train_text_head, train_speech_head=args.train_speech_head,
        full_ft=args.full_ft,
    ).to(dev)
    del cosy_lm
    gen_ctc_head = GenCTCHead(HID, len(id2char)).to(dev) if (args.gen_ctc_weight > 0) else None

    named = list(model.named_parameters())
    def grp(pred):
        return [p for n, p in named if p.requires_grad and pred(n)]
    # backbone = LoRA adapters OR full Qwen layers+norm (exclude cross-attn, grouped separately)
    backbone_params = grp(lambda n: (n.startswith("layers.") or n.startswith("norm.")) and "cross_attn" not in n and "xattn_gate" not in n)
    speech_head_params = grp(lambda n: n.startswith("speech_head."))
    # tied lm_head/embed_tokens may register under either name; catch both.
    text_head_params = grp(lambda n: n.startswith("text_head.") or n.startswith("text_embedding."))
    special_params = grp(lambda n: n.startswith("special_embedding."))
    audio_params = list(audio_enc.parameters())
    gctc_params = list(gen_ctc_head.parameters()) if gen_ctc_head is not None else []
    backbone_lr = args.lr_qwen if args.full_ft else args.lr_lora
    print(f"[params] mode={'full_ft' if args.full_ft else 'lora_r'+str(args.lora_r)} "
          f"prefix_frontend={args.frontend} "
          f"backbone={sum(p.numel() for p in backbone_params)/1e6:.2f}M "
          f"audio_enc={sum(p.numel() for p in audio_params)/1e6:.2f}M "
          f"speech_head={sum(p.numel() for p in speech_head_params)/1e6:.2f}M "
          f"text_head={sum(p.numel() for p in text_head_params)/1e6:.2f}M "
          f"gen_ctc={sum(p.numel() for p in gctc_params)/1e6:.3f}M blank={blank} "
          f"text_w={args.text_weight} speech_w={args.speech_weight}", flush=True)

    groups = [
        {"params": backbone_params, "base_lr": backbone_lr},
        {"params": audio_params, "base_lr": args.lr_audio},
    ]
    if speech_head_params:
        groups.append({"params": speech_head_params, "base_lr": args.lr_speech_head})
    if text_head_params:
        groups.append({"params": text_head_params, "base_lr": args.lr_text_head})
    if special_params:
        groups.append({"params": special_params, "base_lr": args.lr_special})
    if gctc_params:
        groups.append({"params": gctc_params, "base_lr": args.lr_gctc})
    front_params_B = frontend.trainable_parameters() if args.unfreeze_frontend > 0 else []
    if front_params_B:
        groups.append({"params": front_params_B, "base_lr": args.lr_frontend, "is_frontend": True})
    alpha_params_D = list(alpha_head.parameters()) if alpha_head is not None else []
    if alpha_params_D:
        groups.append({"params": alpha_params_D, "base_lr": args.lr_alpha})
    opt = torch.optim.AdamW(groups, lr=backbone_lr, betas=(0.9, 0.98), weight_decay=0.01)
    train_params = [p for g in groups for p in g["params"]]

    start_step = 0
    last = os.path.join(args.out, "last.pt")
    load_path = last if args.resume and os.path.exists(last) else args.init_ckpt
    if load_path:
        ck = _cpdsr_checkpoint_load(load_path, map_location="cpu")
        # init_adapt.pt uses r=2, alpha=8 (scale=4). Preserve that function
        # when expanding to r=8, alpha=16 (scale=2) by scaling copied B by 2.
        lora_scale_ratio = 1.0
        if load_path != last and not args.full_ft and args.lora_r == 8 and args.lora_alpha == 16:
            lora_scale_ratio = 2.0
        model.load_trainable_state_dict(ck["model"], expand_lora_scale=lora_scale_ratio)
        if args.unfreeze_frontend > 0 and "frontend_trainable" in ck:
            frontend.load_state_dict_trainable(ck["frontend_trainable"]); print("[resume] loaded frontend_trainable", flush=True)
        if "opt" in ck and not (load_path != last and args.reset_init_optimizer):
            try:
                opt.load_state_dict(ck["opt"]); print("[resume] loaded optimizer state", flush=True)
            except Exception as _e:
                print(f"[resume] opt load skipped: {type(_e).__name__} {_e}", flush=True)
        elif "opt" in ck:
            print("[init] optimizer state intentionally reset for cross-output initialization", flush=True)
        audio_state = ck["audio_enc"]
        try:
            audio_enc.load_state_dict(audio_state)
        except RuntimeError:
            # The Mandarin wav2vec2 frontend is 768-D while the shipped WavLM
            # initializer is 1024-D. Reuse every shape-compatible encoder weight
            # and freshly learn only the frontend-specific input projection.
            current = audio_enc.state_dict()
            compatible = {
                name: value for name, value in audio_state.items()
                if name in current and current[name].shape == value.shape
            }
            skipped = sorted(set(audio_state) - set(compatible))
            audio_enc.load_state_dict(compatible, strict=False)
            print(f"[init] partially loaded audio encoder; skipped shape-mismatched keys: {skipped}", flush=True)
        if gen_ctc_head is not None and "gen_ctc_head" in ck:
            try:
                gen_ctc_head.load_state_dict(ck["gen_ctc_head"])
            except RuntimeError as error:
                if load_path == last:
                    raise
                print(f"[init] skipped language-specific GenCTC head: {error}", flush=True)
        if alpha_head is not None and "alpha_head" in ck:
            alpha_head.load_state_dict(ck["alpha_head"]); print("[resume] loaded alpha_head", flush=True)
        start_step = int(ck["step"])
        if load_path != last:
            start_step = 0
        print(f"[resume] {load_path} step={start_step}", flush=True)
    if args.smoke:
        args.steps = start_step + 4

    def lr_scale(s):
        return s / max(1, args.warmup) if s < args.warmup else (args.warmup ** 0.5) / max(1, s) ** 0.5

    step = start_step
    ep = 0
    t0 = time.time()
    flow_holder = {"cosy": None}
    roll = {"loss": 0.0, "text_loss": 0.0, "speech_loss": 0.0, "text_acc": 0.0, "speech_acc": 0.0,
            "gen_ctc": 0.0, "aux_ctc": 0.0, "front_ctc": 0.0, "qua": 0.0}
    model.train(); audio_enc.train()
    if gen_ctc_head is not None:
        gen_ctc_head.train()
    if alpha_head is not None:
        alpha_head.train()
    while not args.steps or step < args.steps:
        ep += 1
        _batches = token_budget_batches_cap(tr_lens, args.max_tokens, args.max_bsz, shuffle=True, seed=ep)
        if ddp:
            _usable = (len(_batches) // world) * world
            _batches = _batches[:_usable]
        for _ddp_i, bidx in enumerate(_batches):
            if ddp and (_ddp_i % world) != rank:
                continue
            if args.steps and step >= args.steps:
                break
            sc = lr_scale(step)
            for g in opt.param_groups:
                _fw = min(1.0, step / max(1, args.frontend_warmup)) if (g.get("is_frontend") and args.frontend_warmup > 0) else 1.0
                g["lr"] = g["base_lr"] * sc * _fw
            items = [tr_ds[i] for i in bidx]
            ya = [it[0] for it in items]
            sids = [tok.speech(it[1]) for it in items]
            texts = [it[2] for it in items]
            tids = None
            feat, ctc_arg, nvalids, pblank = encode_feats_ctc_probs(frontend, ya, dev)
            if alpha_head is not None:
                pblank = 1.0 - alpha_head.compute(feat, frontend)  # D: independent alpha -> reuse cif via pblank=1-alpha
            comp = compress_batch(feat, ctc_arg, nvalids, blank, args.compress,
                                  pblank=pblank)
            mem896 = mem_valid = None
            prefix, _ = audio_enc.encode_list(comp, dev)
            emb, plens, vlens, text_tgt, speech_tgt = make_prefix_batch(model, prefix, sids, dev, text_ids=tids)
            hidden = model.forward_hidden(emb, plens, vlens, mem=mem896, mem_valid=mem_valid)
            active_tw = 0.0
            loss, st = loss_acc(model, hidden, text_tgt, speech_tgt, active_tw, args.speech_weight)
            st["gen_ctc"] = 0.0
            st["aux_ctc"] = 0.0
            if gen_ctc_head is not None:
                gctc = gen_ctc_loss(gen_ctc_head, hidden, speech_tgt, texts, char2id_B, blank)
                ramp = min(1.0, max(0.0, step / max(1, args.gen_ctc_ramp_steps)))
                loss = loss + args.gen_ctc_weight * ramp * gctc
                st["gen_ctc"] = float(gctc.detach().cpu())
            if args.frontend_ctc_weight > 0 and args.unfreeze_frontend > 0:
                fctc_B = frontend_ctc_loss_B(frontend, feat, nvalids, texts, char2id_B, blank)
                loss = loss + args.frontend_ctc_weight * fctc_B
                st["front_ctc"] = float(fctc_B.detach().cpu())
            if args.compress == "cif" and args.quantity_weight > 0:
                if args.quantity_mode == "band_ctc":
                    qua_C = cif_quantity_band_D(pblank, ctc_arg, nvalids, blank)
                else:
                    qua_C = cif_quantity_loss_C(pblank, nvalids, texts, char2id_B, blank)
                loss = loss + args.quantity_weight * qua_C
                st["qua"] = float(qua_C.detach().cpu())
            _finite = torch.tensor([1 if torch.isfinite(loss).item() else 0], device=dev, dtype=torch.int32)
            if ddp:
                dist.all_reduce(_finite, op=dist.ReduceOp.MIN)
            if int(_finite.item()) == 0:
                opt.zero_grad(set_to_none=True); step += 1; continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if ddp:
                ddp_sync_grads(train_params, world)
            gn = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
            roll["loss"] += float(loss.detach().cpu())
            for k in st:
                roll[k] += st[k]
            step += 1
            if step % args.log_every == 0:
                dt = time.time() - t0; t0 = time.time()
                peak = torch.cuda.max_memory_allocated() / 1e9
                den = max(args.log_every, 1)
                if is_main:
                    print(f"step {step} loss {roll['loss']/den:.3f} speech {roll['speech_loss']/den:.3f} "
                          f"text {roll['text_loss']/den:.3f} text_acc {roll['text_acc']/den:.3f} "
                          f"aux_ctc {roll['aux_ctc']/den:.3f} gen_ctc {roll['gen_ctc']/den:.3f} front_ctc {roll['front_ctc']/den:.3f} qua {roll['qua']/den:.3f} "
                          f"speech_acc {roll['speech_acc']/den:.3f} "
                          f"gn {float(gn):.2f} {den/max(dt,1e-6):.2f}it/s peak {peak:.1f}G world {world}", flush=True)
                for k in roll:
                    roll[k] = 0.0
            if args.sample_every > 0 and step % args.sample_every == 0:
                if is_main:
                    sample_progress(step, progress_rows, model, audio_enc, frontend, tok, args, dev,
                                    blank, id2char, flow_holder, alpha_head=alpha_head)
                if ddp:
                    dist.barrier()
            if step % args.eval_every == 0 or step == args.steps:
                if is_main:
                    val = validate(model, audio_enc, frontend, tok, va_ds, va_b, dev, blank, args,
                                   alpha_head=alpha_head)
                    ck = {"step": step,
                          "model": model.trainable_state_dict(), "audio_enc": audio_enc.state_dict(),
                          "args": vars(args), "val": val}
                    if gen_ctc_head is not None:
                        ck["gen_ctc_head"] = gen_ctc_head.state_dict()
                    if alpha_head is not None:
                        ck["alpha_head"] = alpha_head.state_dict()
                    if args.unfreeze_frontend > 0:
                        ck["frontend_trainable"] = frontend.state_dict_trainable()
                    ck["opt"] = opt.state_dict()
                    if not args.no_save:
                        torch.save(ck, last)
                        if step == args.steps and args.unfreeze_frontend > 0:
                            _fdir = os.path.join(args.out, "frontend_adapted")
                            try:
                                frontend.model.save_pretrained(_fdir)
                                for _fn in ("vocab.json", "preprocessor_config.json", "tokenizer_config.json", "special_tokens_map.json"):
                                    _sf = os.path.join(args.w2v_ckpt, _fn)
                                    if os.path.exists(_sf):
                                        _shutil_b.copy(_sf, _fdir)
                                print(f"[STAGE-B] exported frontend_adapted at step {step}", flush=True)
                            except Exception as _e:
                                print(f"[STAGE-B] frontend export failed: {type(_e).__name__} {_e}", flush=True)
                        if args.milestone_every > 0 and step % args.milestone_every == 0:
                            _ckm = {k: v for k, v in ck.items() if k != "opt"}
                            torch.save(_ckm, os.path.join(args.out, f"step_{step}.pt"))
                    print(f"[val] step {step} loss {val['loss']:.3f} speech_loss {val['speech_loss']:.3f} "
                          f"text_acc {val['text_acc']:.3f} speech_acc {val['speech_acc']:.3f}", flush=True)
                if ddp:
                    dist.barrier()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
