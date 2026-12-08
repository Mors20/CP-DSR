"""Content reward for RL, faithful to the official CosyVoice2 GRPO recipe
(examples/grpo/cosyvoice2/token2wav_asr_server.py):

    token2wav (CosyVoice2 flow + HiFT) -> ASR -> WER -> reward = clamp(1 - tanh(3*WER), 0, 1)

The ONLY deliberate deviations from the official server (both pre-decided):
  * ASR judge = whisper-medium instead of SenseVoice (English task; user's choice).
    -> word-level WER instead of pinyin-level WER (English), same 1-tanh(3c) mapping.
  * speaker = the fixed Piper target voice (our eval protocol) instead of a random
    zero-shot prompt, so the reward matches how RECON is scored downstream.

WER normalisation is copied verbatim from asr_compare_listen.py so the reward is on the
exact same scale as the headline RECON metric.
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

import os, re, tempfile, subprocess, json, sys
import numpy as np
import torch
import jiwer
import path_config as P
from cosy_decode import load_cosy_full, decode_tokens

_WER_T = jiwer.Compose([
    jiwer.RemoveMultipleSpaces(), jiwer.Strip(),
    jiwer.ReduceToListOfListOfWords(),
])


def norm(s):
    s = str(s).upper()
    s = re.sub(r"[^A-Z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wer(ref, hyp):
    ref, hyp = norm(ref), norm(hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def capped_wer(ref, hyp):
    return min(1.0, wer(ref, hyp))


class JasperClient:
    def __init__(self):
        base = os.environ.get("AUTODL_TMP", _cpdsr_path(''))
        py = os.environ.get("JASPER_PY", os.path.join(base, "conda_envs", "jasper", "bin", "python"))
        worker = os.environ.get("JASPER_WORKER", os.path.join(os.path.dirname(__file__), "jasper_asr_worker.py"))
        os.makedirs(os.path.join(base, "maskgct_whisper_s2a", "logs"), exist_ok=True)
        os.makedirs(os.path.join(base, "jtmp"), exist_ok=True)
        os.makedirs(os.path.join(base, "hf_cache"), exist_ok=True)
        env = os.environ.copy()
        env.setdefault("HF_HOME", os.path.join(base, "hf_cache"))
        env.setdefault("TRANSFORMERS_CACHE", os.path.join(base, "hf_cache"))
        env.setdefault("TMPDIR", os.path.join(base, "jtmp"))
        env["PATH"] = os.path.join(base, "ffmpeg_bin") + os.pathsep + env.get("PATH", "")
        # Keep Jasper on CPU; GRPO already occupies the rank GPU.
        env["CUDA_VISIBLE_DEVICES"] = ""
        rank = env.get("RANK", "0")
        log_path = os.path.join(base, "maskgct_whisper_s2a", "logs", f"jasper_worker_rank{rank}_{os.getpid()}.log")
        self._err = open(log_path, "ab", buffering=0)
        self.proc = subprocess.Popen(
            [py, worker],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._err,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self.proc.stdout.readline()
        msg = _cpdsr_json_loads(ready)
        if not msg.get("ready"):
            raise RuntimeError(f"Jasper worker failed to become ready: {ready}")

    def transcribe_many(self, paths):
        self.proc.stdin.write(json.dumps({"paths": paths}) + "\n")
        self.proc.stdin.flush()
        resp = _cpdsr_json_loads(self.proc.stdout.readline())
        if "error" in resp:
            raise RuntimeError(resp.get("trace") or resp.get("message"))
        return resp["hyps"]

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass
        try:
            self._err.close()
        except Exception:
            pass


class ContentReward:
    """Loads flow+HiFT (llm dropped) and an ASR judge once; scores speech-token candidates."""

    def __init__(self, cosy_model, cosy_root, dev="cuda", asr="small", fp16=True):
        sys.path.insert(0, cosy_root)
        from cosyvoice.cli.cosyvoice import CosyVoice2
        self.cosy = CosyVoice2(cosy_model, fp16=fp16)
        self.cosy.model.llm = None
        self._fp16 = fp16
        self._tmp = tempfile.mkdtemp(prefix="rlreward_")
        self._jasper = None
        self._asr_name = str(asr).lower()
        self._use_capped_wer = self._asr_name.endswith("_capped") or "capped" in self._asr_name
        base_asr_name = self._asr_name.replace("_capped", "")
        if base_asr_name in {"jasper", "nemo", "jasper_cpu"}:
            self.asr = None
            self._jasper = JasperClient()
        else:
            import whisper
            self.asr = whisper.load_model(asr, download_root=getattr(P, "WHISPER_ROOT", None), device=dev)

    def __del__(self):
        if getattr(self, "_jasper", None) is not None:
            self._jasper.close()

    @torch.no_grad()
    def transcribe(self, wav_path):
        if self._jasper is not None:
            return self._jasper.transcribe_many([wav_path])[0]
        return self.asr.transcribe(wav_path, language="en", fp16=self._fp16)["text"]

    @torch.no_grad()
    def score_one(self, speech_ids, emb_wav, gt_text):
        """speech_ids: list[int]; emb_wav: path to the target-voice wav (speaker emb);
        gt_text: reference text. Returns (reward, wer, asr_text)."""
        if not speech_ids:
            return 0.0, 1.0, ""
        wp = os.path.join(self._tmp, "cand.wav")
        decode_tokens(self.cosy, speech_ids, emb_wav, wp)
        hyp = self.transcribe(wp)
        c = capped_wer(gt_text, hyp) if self._use_capped_wer else wer(gt_text, hyp)
        r = 1.0 - np.tanh(3.0 * c)
        r = float(max(0.0, min(1.0, r)))
        return r, c, hyp

    @torch.no_grad()
    def score_group(self, cand_list, emb_wav, gt_text):
        """Score K candidates for one utterance -> list of (reward, wer, asr_text)."""
        if self._jasper is None:
            return [self.score_one(ids, emb_wav, gt_text) for ids in cand_list]
        paths, valid = [], []
        for i, ids in enumerate(cand_list):
            if not ids:
                valid.append(None)
                continue
            wav_path = os.path.join(self._tmp, f"cand_{os.getpid()}_{i}.wav")
            decode_tokens(self.cosy, ids, emb_wav, wav_path)
            paths.append(wav_path)
            valid.append(len(paths) - 1)
        hyps = self._jasper.transcribe_many(paths) if paths else []
        out = []
        for idx in valid:
            if idx is None:
                out.append((0.0, 1.0, ""))
                continue
            hyp = hyps[idx]
            c = capped_wer(gt_text, hyp) if self._use_capped_wer else wer(gt_text, hyp)
            r = float(max(0.0, min(1.0, 1.0 - np.tanh(3.0 * c))))
            out.append((r, c, hyp))
        return out


if __name__ == "__main__":
    # Sanity: reward(good target audio) should be HIGH, reward(garbage) LOW.
    import argparse, json, random
    ap = argparse.ArgumentParser()
    ap.add_argument("--cosy_model", default=os.path.join(P.DATA_ROOT, "pretrained_models", "CosyVoice2-0.5B"))
    ap.add_argument("--cosy_root", default=_cpdsr_path('CosyVoice'))
    ap.add_argument("--token_cache", default=os.path.join(P.DATA_ROOT, "cosyvoice_token_cache_v6"))
    ap.add_argument("--manifest", default=os.path.join(P.DATA_ROOT, "piper_tgt", "pairs_val_torgo_path_filt04.jsonl"))
    ap.add_argument("--n", type=int, default=5)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    import sys
    sys.path.insert(0, args.cosy_root)
    from train_cosyvoice_xattn_text_token_v7_native_midcross import CosyTokenCache, load_cosy_components
    dev = "cuda"
    _, tf = load_cosy_components(args.cosy_model, args.cosy_root, dev)
    tc = CosyTokenCache(tf, args.token_cache)
    R = ContentReward(args.cosy_model, args.cosy_root, dev)
    rows = [_cpdsr_json_loads(l) for l in open(args.manifest, encoding="utf-8")][: args.n]
    print(f"{'ref':30s} {'r(TARGET)':>10s} {'wer':>6s} | {'r(SHUFFLED)':>11s} {'wer':>6s}")
    for r in rows:
        ref = r.get("text_norm") or r.get("text")
        toks = [int(x) for x in tc.speech(r["tgt"])]
        rr, cc, _ = R.score_one(toks, r["tgt"], ref)                  # correct tokens
        bad = toks[:]; random.shuffle(bad)
        rb, cb, _ = R.score_one(bad, r["tgt"], ref)                   # shuffled -> should be bad
        print(f"{ref[:30]:30s} {rr:10.3f} {cc:6.2f} | {rb:11.3f} {cb:6.2f}")
