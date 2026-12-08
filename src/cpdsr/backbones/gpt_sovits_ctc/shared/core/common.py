"""Shared utilities for the MaskGCT + Whisper-condition S2A experiment.

Design (see plan): we DO NOT modify any MaskGCT code. We reuse MaskGCT_S2A
(compute_loss / reverse_diffusion both take a CONTINUOUS cond of shape (B,T,1024))
and feed it Whisper-encoder embeddings through a small adapter, bypassing the
discrete cond_emb path. Everything is frame-aligned at 50 Hz.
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

import os, json, math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import path_config as P

AMPHION = P.AMPHION_ROOT
MASKGCT_CFG = os.path.join(AMPHION, "models/tts/maskgct/config/maskgct.json")
CKPT_DIR = P.MASKGCT_CKPT_DIR
WHISPER_ROOT = P.WHISPER_ROOT

ACOUSTIC_ENC_CKPT = os.path.join(CKPT_DIR, "acoustic_codec/model.safetensors")
ACOUSTIC_DEC_CKPT = os.path.join(CKPT_DIR, "acoustic_codec/model_1.safetensors")
S2A_1LAYER_CKPT = os.path.join(CKPT_DIR, "s2a_model/s2a_model_1layer/model.safetensors")
S2A_FULL_CKPT = os.path.join(CKPT_DIR, "s2a_model/s2a_model_full/model.safetensors")
T2S_CKPT = os.path.join(CKPT_DIR, "t2s_model/model.safetensors")
SEMANTIC_CODEC_CKPT = os.path.join(CKPT_DIR, "semantic_codec/model.safetensors")
W2VBERT_STATS = os.path.join(AMPHION, "models/tts/maskgct/ckpt/wav2vec2bert_stats.pt")

CODEC_SR = 24000
WHISPER_SR = 16000
FRAME_HZ = 50  # both whisper-encoder and acoustic codec operate at 50 Hz


# ---- minimal replica of Amphion utils.util.JsonHParams (avoids ruamel/json5 deps) ----
class HP:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, HP(v) if isinstance(v, dict) else v)


def load_cfg(path=MASKGCT_CFG):
    with open(path) as f:
        return HP(_cpdsr_json_load(f))


# ---- model builders (mirror maskgct_utils.build_*; cfg via HP) ----
def build_s2a_1layer(device, cfg=None):
    from models.tts.maskgct.maskgct_s2a import MaskGCT_S2A
    cfg = cfg or load_cfg()
    m = MaskGCT_S2A(cfg=cfg.model.s2a_model.s2a_1layer)
    return m.to(device)


def build_s2a_full(device, cfg=None):
    from models.tts.maskgct.maskgct_s2a import MaskGCT_S2A
    cfg = cfg or load_cfg()
    m = MaskGCT_S2A(cfg=cfg.model.s2a_model.s2a_full)   # num_quantizer=12, predict_layer_1=False
    return m.to(device)


def build_s2a_semantic(device):
    """DIAGNOSTIC: additive (frame-aligned) same-length S2A but target = SEMANTIC
    (1 codebook, vocab 8192) instead of acoustic (1024). Same conditioning mechanism
    as the acoustic S2A that worked (cond=adapter(whisper) added at every frame).
    Built from kwargs (cfg=None) so we can override codebook_size to 8192. Trains from
    scratch (acoustic 1-layer pretrained has codebook 1024 -> cannot warm-start emb/logits).
    """
    from models.tts.maskgct.maskgct_s2a import MaskGCT_S2A
    m = MaskGCT_S2A(num_quantizer=1, hidden_size=1024, num_layers=16, num_heads=16,
                    codebook_size=8192, cfg_scale=0.15, mask_layer_schedule="linear",
                    cond_codebook_size=8192, cond_dim=1024, predict_layer_1=True, cfg=None)
    return m.to(device)


def build_acoustic_codec(device, cfg=None):
    from models.codec.amphion_codec.codec import CodecEncoder, CodecDecoder
    cfg = cfg or load_cfg()
    enc = CodecEncoder(cfg=cfg.model.acoustic_codec.encoder).to(device).eval()
    dec = CodecDecoder(cfg=cfg.model.acoustic_codec.decoder).to(device).eval()
    return enc, dec


def load_pretrained(model, ckpt, strict=False):
    import safetensors.torch
    missing, unexpected = safetensors.torch.load_model(model, ckpt, strict=strict)
    return missing, unexpected


def load_pretrained_filtered(model, ckpt):
    """Warm-start: load only checkpoint params whose shape matches the model.
    Skips shape-mismatched layers (e.g. cond_emb/to_logit when target codebook differs).
    """
    import safetensors.torch
    sd = safetensors.torch.load_file(ckpt)
    msd = model.state_dict()
    keep = {k: v for k, v in sd.items() if k in msd and msd[k].shape == v.shape}
    skipped = [k for k in sd if k not in keep]
    model.load_state_dict(keep, strict=False)
    return len(keep), skipped


# ---- Variable-length cb0 model (network 1): MaskGCT_T2S adapted, target=cb0, cond=Whisper-emb ----
class _Cfg:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def build_t2s_prefix(device, cond_codebook_size=8192, cfg=None):
    """MaskGCT_T2S backbone (DiffLlamaPrefix, in-context variable-length).
    cond_codebook_size=8192 -> semantic target (Option 2, full warm-start of cond_emb/to_logit);
    cond_codebook_size=1024 -> cb0 target (Option 1)."""
    from models.tts.maskgct.maskgct_t2s import MaskGCT_T2S
    base = (cfg or load_cfg()).model.t2s_model
    c = _Cfg(hidden_size=base.hidden_size, num_layers=base.num_layers, num_heads=base.num_heads,
             cfg_scale=base.cfg_scale, cond_dim=base.cond_dim,
             cond_codebook_size=cond_codebook_size, use_phone_cond=True)
    return MaskGCT_T2S(cfg=c).to(device)


def build_t2s_cb0(device, cfg=None):
    return build_t2s_prefix(device, 1024, cfg)


def build_semantic_codec(device, cfg=None):
    from models.codec.kmeans.repcodec_model import RepCodec
    c = (cfg or load_cfg()).model.semantic_codec
    return RepCodec(cfg=c).to(device).eval()


class SemanticExtractor:
    """Piper wav (16k) -> MaskGCT semantic tokens (T,) at 50Hz. (w2v-bert layer-17 + RepCodec quantize.)"""
    def __init__(self, device):
        from transformers import Wav2Vec2BertModel, SeamlessM4TFeatureExtractor
        self.device = device
        self.proc = SeamlessM4TFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.model = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0").to(device).eval()
        stat = _cpdsr_checkpoint_load(W2VBERT_STATS)
        self.mean = stat["mean"].to(device)
        self.std = torch.sqrt(stat["var"]).to(device)
        self.codec = build_semantic_codec(device)
        load_pretrained(self.codec, SEMANTIC_CODEC_CKPT)

    @torch.no_grad()
    def extract(self, wav16k):
        if torch.is_tensor(wav16k):
            wav16k = wav16k.cpu().numpy()
        inputs = self.proc(wav16k, sampling_rate=16000, return_tensors="pt")
        feat_in = inputs["input_features"].to(self.device)
        amask = inputs["attention_mask"].to(self.device)
        vq = self.model(input_features=feat_in, attention_mask=amask, output_hidden_states=True)
        feat = vq.hidden_states[17]                       # (1, T, 1024)
        feat = (feat - self.mean) / self.std
        code, _ = self.codec.quantize(feat)               # (1, T)
        return code[0].cpu()                              # (T,)


class WhisperPrefixCb0(nn.Module):
    """Network 1: Whisper-emb (variable len N) -> cb0 (len M), in-context via DiffLlamaPrefix.
    Bypasses phone_emb; feeds adapter(whisper_emb) as the prefix `phone_embedding`.
    """
    def __init__(self, t2s, whisper_dim=1024):
        super().__init__()
        self.t2s = t2s
        h = t2s.hidden_size
        self.adapter = nn.Sequential(nn.Linear(whisper_dim, h), nn.LayerNorm(h))

    def prefix(self, whisper_emb):
        return self.adapter(whisper_emb)                 # (B, N, hidden)

    def compute_loss(self, cb0, x_mask, whisper_emb, whisper_mask):
        # cb0: (B, M) long ; x_mask: (B, M) ; whisper_emb: (B, N, 1024) ; whisper_mask: (B, N)
        pe = self.prefix(whisper_emb)
        return self.t2s.compute_loss(cb0, x_mask, phone_embedding=pe, phone_mask=whisper_mask)


def masked_ce_single(out):
    """For MaskGCT_T2S.compute_loss output (single-layer target). -> (loss, n_correct, n_total)."""
    import torch.nn.functional as F
    logits, final_mask, x0, prompt_len, mask_prob = out
    target = x0                                          # (B, M)
    C_ = logits.size(-1)
    ce = F.cross_entropy(logits.reshape(-1, C_), target.reshape(-1), reduction="none")
    fm = final_mask.reshape(-1).float()
    denom = fm.sum().clamp(min=1.0)
    loss = (ce * fm).sum() / denom
    with torch.no_grad():
        pred = logits.argmax(-1).reshape(-1)
        correct = ((pred == target.reshape(-1)).float() * fm).sum()
    return loss, correct.item(), denom.item()


# ---- acoustic tokens (target) ----
@torch.no_grad()
def encode_acoustic(enc, dec, wav24k, device):
    """wav24k: 1-D float tensor/np at 24kHz -> LongTensor (T, 12)."""
    if not torch.is_tensor(wav24k):
        wav24k = torch.from_numpy(np.asarray(wav24k))
    sp = wav24k.float().to(device).unsqueeze(0)          # (1, N)
    vq_emb = enc(sp.unsqueeze(1))                         # (1, 1, N) -> (1, C, T)
    _, vq, _, _, _ = dec.quantizer(vq_emb)               # vq: (Q, 1, T)
    code = vq.permute(1, 2, 0)[0]                         # (T, 12)
    return code.long().cpu()


# ---- Whisper-encoder embeddings (condition) ----
class WhisperFeat:
    """Whisper-medium frozen encoder -> (T, 1024) at 50 Hz, cropped to valid length."""
    def __init__(self, device, model_size="medium"):
        import whisper
        self.whisper = whisper
        self.device = device
        self.model = whisper.load_model(model_size, device=device, download_root=WHISPER_ROOT)
        self.model.eval()
        self.n_mels = self.model.dims.n_mels
        self.N_FRAMES = whisper.audio.N_FRAMES  # 3000

    @torch.no_grad()
    def extract(self, wav16k):
        """wav16k: 1-D float tensor/np at 16kHz -> (T_valid, 1024) cpu float."""
        if not torch.is_tensor(wav16k):
            wav16k = torch.from_numpy(np.asarray(wav16k))
        audio = wav16k.float()
        mel = self.whisper.log_mel_spectrogram(audio, n_mels=self.n_mels)   # (n_mels, n_mel_frames)
        n_valid = min(mel.shape[-1] // 2, self.N_FRAMES // 2)               # enc downsamples mel by 2
        mel = self.whisper.pad_or_trim(mel, self.N_FRAMES).to(self.device)  # (n_mels, 3000)
        x = self.model.encoder(mel.unsqueeze(0))                            # (1, 1500, 1024)
        return x[0, :n_valid].float().cpu()


# ---- resample helper ----
def load_resample(path, target_sr):
    """Load any wav -> mono float32 numpy at target_sr."""
    import soundfile as sf, librosa
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    return y


# ---- Whisper-conditioned S2A wrapper ----
class WhisperCondS2A(nn.Module):
    """Pretrained MaskGCT_S2A (unchanged) + a Whisper->cond adapter.
    Bypasses s2a.cond_emb; feeds adapter(whisper_emb) as the continuous cond.
    """
    def __init__(self, s2a, whisper_dim=1024, cond_dim=1024, use_ln=True):
        super().__init__()
        self.s2a = s2a
        layers = [nn.Linear(whisper_dim, cond_dim)]
        if use_ln:
            layers.append(nn.LayerNorm(cond_dim))
        self.adapter = nn.Sequential(*layers)
        # near-identity init so step-0 cond ~= whisper emb
        with torch.no_grad():
            lin = self.adapter[0]
            if whisper_dim == cond_dim:
                lin.weight.copy_(torch.eye(cond_dim))
            else:
                nn.init.xavier_uniform_(lin.weight)
            lin.bias.zero_()

    def cond_from_whisper(self, whisper_emb):
        return self.adapter(whisper_emb)          # (B, T, cond_dim)

    def compute_loss(self, acoustic_x0, x_mask, whisper_emb):
        cond = self.cond_from_whisper(whisper_emb)
        return self.s2a.compute_loss(acoustic_x0, x_mask, cond)


# =====================================================================================
# Path 2(b): variable-length conversion = cross-attention RESAMPLER -> prompt-free S2A.
#   whisper(B,N,1024) --[resampler]--> cond(B,M,1024) --[S2A additive, NO prompt]--> acoustic(B,M,12)
# The resampler maps the SOURCE timeline (N) to the TARGET timeline (M); the cross-attention
# learns the non-uniform-but-monotonic alignment end-to-end. No interpolation as the answer,
# no GT/prompt tokens anywhere (s2a.cfg_scale forced to 1.0 => forward_diffusion prompt_len=0).
# =====================================================================================

def build_s2a_unified(device):
    """12-codebook S2A that predicts ALL layers (predict_layer_1=True) -> one model does cb0..cb11
    in a single reverse_diffusion(gt_code=None). Warm-startable from s2a_full (shapes match;
    only to_logits[0] is fresh since s2a_full never trained the cb0 head)."""
    from models.tts.maskgct.maskgct_s2a import MaskGCT_S2A
    m = MaskGCT_S2A(num_quantizer=12, hidden_size=1024, num_layers=16, num_heads=16,
                    codebook_size=1024, cfg_scale=0.15, mask_layer_schedule="linear",
                    cond_codebook_size=8192, cond_dim=1024, predict_layer_1=True, cfg=None)
    return m.to(device)


def build_s2a_encodec8(device):
    """Prompt-free S2A backbone for EnCodec 24 kHz bandwidth-6 targets.

    EnCodec at 6 kbps uses 8 RVQ codebooks with 1024 entries each. This keeps the
    MaskGCT S2A/DiffLlama network shape but changes only the number of acoustic
    quantizers from MaskGCT's 12 to EnCodec's 8.
    """
    from models.tts.maskgct.maskgct_s2a import MaskGCT_S2A
    m = MaskGCT_S2A(num_quantizer=8, hidden_size=1024, num_layers=16, num_heads=16,
                    codebook_size=1024, cfg_scale=1.0, mask_layer_schedule="uniform",
                    cond_codebook_size=8192, cond_dim=1024, predict_layer_1=True, cfg=None)
    return m.to(device)


def frac_pos_batch(lengths, Lmax, dim, device):
    """Sinusoidal encoding of FRACTIONAL position p=j/(len-1) in [0,1] per sample, (B,Lmax,dim).
    A query at relative position p and a source frame at the same relative position get aligned
    encodings -> soft monotonic/near-uniform prior the cross-attention then refines (non-uniform)."""
    B = lengths.shape[0]
    j = torch.arange(Lmax, device=device).float().unsqueeze(0).expand(B, Lmax)   # (B,Lmax)
    frac = j / (lengths.float().unsqueeze(1) - 1.0).clamp(min=1.0)               # (B,Lmax) in [0,1]
    div = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    ang = frac.unsqueeze(-1) * 1000.0 * div.view(1, 1, -1)                        # (B,Lmax,dim/2)
    pe = torch.zeros(B, Lmax, dim, device=device)
    pe[..., 0::2] = torch.sin(ang)
    pe[..., 1::2] = torch.cos(ang)
    return pe


class _ResamplerBlock(nn.Module):
    def __init__(self, dim, n_heads, ffn):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(dim); self.ln2 = nn.LayerNorm(dim); self.ln3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))

    def forward(self, x, x_pad, src, src_pad):
        # x:(B,M,d) queries; src:(B,N,d); x_pad/src_pad:(B,*) True=pad
        h = self.ln1(x)
        x = x + self.self_attn(h, h, h, key_padding_mask=x_pad, need_weights=False)[0]
        h = self.ln2(x)
        x = x + self.cross_attn(h, src, src, key_padding_mask=src_pad, need_weights=False)[0]
        x = x + self.ffn(self.ln3(x))
        return x


class WhisperResampler(nn.Module):
    """Cross-attention length adaptor. whisper(B,N,1024) -> cond(B,M,1024), M = per-sample target len."""
    def __init__(self, dim=1024, n_layers=4, n_heads=8, ffn=2048):
        super().__init__()
        self.dim = dim
        self.in_ln = nn.LayerNorm(dim)
        self.q_base = nn.Parameter(torch.zeros(1, 1, dim)); nn.init.normal_(self.q_base, std=0.02)
        self.blocks = nn.ModuleList([_ResamplerBlock(dim, n_heads, ffn) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, whisper, src_mask, Ms):
        # whisper:(B,N,dim); src_mask:(B,N) 1=valid; Ms:(B,) per-sample target lengths (long tensor)
        B, N, d = whisper.shape
        dev = whisper.device
        Mmax = int(Ms.max().item())
        src_len = src_mask.sum(1).long()                                  # (B,)
        src = self.in_ln(whisper) + frac_pos_batch(src_len, N, d, dev)    # (B,N,d)
        src_pad = (src_mask == 0)                                         # (B,N) True=pad
        qpos = frac_pos_batch(Ms.long(), Mmax, d, dev)                    # (B,Mmax,d)
        x = self.q_base + qpos                                            # (B,Mmax,d)
        ar = torch.arange(Mmax, device=dev).unsqueeze(0)                  # (1,Mmax)
        x_pad = ar >= Ms.long().unsqueeze(1)                             # (B,Mmax) True=pad
        for blk in self.blocks:
            x = blk(x, x_pad, src, src_pad)
        return self.out(self.out_ln(x))                                  # (B,Mmax,d)


class WhisperResamplerS2A(nn.Module):
    """Resampler -> prompt-free S2A. cfg_scale=1.0 forces forward_diffusion prompt_len=0
    (NO ground-truth acoustic tokens ever visible as a prompt). cond carries content per
    TARGET frame; the fixed single target voice (Piper) is baked in by training on Piper targets.

    Two-stage use (shared resampler):
      stage 1: s2a = s2a_1layer, freeze_resampler=False -> trains resampler + cb0 head
      stage 2: s2a = s2a_full,   freeze_resampler=True  -> resampler frozen, trains cb1-11
    """
    def __init__(self, s2a, resampler, freeze_resampler=False):
        super().__init__()
        self.s2a = s2a
        self.resampler = resampler
        self.freeze_resampler = freeze_resampler
        self.s2a.cfg_scale = 1.0                       # <- kills the GT-token prompt branch

    def cond(self, whisper, src_mask, Ms):
        return self.resampler(whisper, src_mask, Ms)

    def compute_loss(self, acoustic, x_mask, whisper, src_mask, Ms):
        if self.freeze_resampler:
            with torch.no_grad():
                cond = self.resampler(whisper, src_mask, Ms).detach()
        else:
            cond = self.resampler(whisper, src_mask, Ms)   # (B,Mmax,1024) target timeline
        return self.s2a.compute_loss(acoustic, x_mask, cond)


def masked_ce(out, reduce=True):
    """Given MaskGCT_S2A.compute_loss output tuple -> (loss, n_correct, n_total)."""
    import torch.nn.functional as F
    logits, mask_layer, final_mask, x0, prompt_len, mask_prob = out
    ml = int(mask_layer.item()) if torch.is_tensor(mask_layer) else int(mask_layer)
    target = x0[:, :, ml]                                   # (B, T)
    C = logits.size(-1)
    ce = F.cross_entropy(logits.reshape(-1, C), target.reshape(-1), reduction="none")  # (B*T,)
    fm = final_mask.reshape(-1).float()                     # (B*T,)
    denom = fm.sum().clamp(min=1.0)
    loss = (ce * fm).sum() / denom
    with torch.no_grad():
        pred = logits.argmax(-1).reshape(-1)
        correct = ((pred == target.reshape(-1)).float() * fm).sum()
    return loss, correct.item(), denom.item()
