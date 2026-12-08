"""Chinese content reward: CosyVoice token2wav -> WeNetSpeech Conformer -> CER."""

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


import json
import os
import subprocess
import sys
import tempfile
import unicodedata

import jiwer
import numpy as np
import torch

from cosy_decode import decode_tokens


def norm_zh(text):
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(char for char in text if char.isalnum())


def cer(ref, hyp):
    ref, hyp = norm_zh(ref), norm_zh(hyp)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.cer(ref, hyp))


class WeNetClient:
    def __init__(self):
        root = os.environ["CDSD_EXPERIMENT_ROOT"]
        python = os.environ.get("WENET_PY", os.path.join(root, "wenet_env", "bin", "python"))
        worker = os.path.join(root, "wenet_asr_worker.py")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HOME"] = os.path.join(root, "wenet_home")
        log_path = os.path.join(root, "logs", f"wenet_worker_{env.get('RANK', '0')}_{os.getpid()}.log")
        self.error_log = open(log_path, "ab", buffering=0)
        self.proc = subprocess.Popen(
            [python, worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.error_log, text=True, bufsize=1, env=env,
        )
        ready = self.proc.stdout.readline()
        if not ready:
            raise RuntimeError(f"WeNet worker exited before ready; inspect {log_path}")
        message = _cpdsr_json_loads(ready)
        if not message.get("ready"):
            raise RuntimeError(f"WeNet worker failed: {message}")

    def transcribe_many(self, paths):
        self.proc.stdin.write(json.dumps({"paths": paths}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        response = _cpdsr_json_loads(self.proc.stdout.readline())
        if "error" in response:
            raise RuntimeError(response.get("trace") or response.get("message"))
        return response["hyps"]

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass
        self.error_log.close()


class ContentReward:
    def __init__(self, cosy_model, cosy_root, dev="cuda", asr="wenetspeech", fp16=True):
        if str(asr).lower() not in {"wenetspeech", "wenet"}:
            raise ValueError("CDSD reward judge is fixed to WeNetSpeech")
        sys.path.insert(0, cosy_root)
        from cosyvoice.cli.cosyvoice import CosyVoice2
        self.cosy = CosyVoice2(cosy_model, fp16=fp16)
        self.cosy.model.llm = None
        self.temp_dir = tempfile.mkdtemp(prefix="cdsd_rl_reward_")
        self.asr = WeNetClient()

    def __del__(self):
        if getattr(self, "asr", None) is not None:
            self.asr.close()

    @torch.no_grad()
    def score_one(self, speech_ids, emb_wav, gt_text):
        return self.score_group([speech_ids], emb_wav, gt_text)[0]

    @torch.no_grad()
    def score_group(self, candidates, emb_wav, gt_text):
        paths, indices = [], []
        for index, token_ids in enumerate(candidates):
            if not token_ids:
                indices.append(None)
                continue
            path = os.path.join(self.temp_dir, f"cand_{os.getpid()}_{index}.wav")
            decode_tokens(self.cosy, token_ids, emb_wav, path)
            paths.append(path)
            indices.append(len(paths) - 1)
        hypotheses = self.asr.transcribe_many(paths) if paths else []
        results = []
        for index in indices:
            if index is None:
                results.append((0.0, 1.0, ""))
                continue
            hypothesis = hypotheses[index]
            error = cer(gt_text, hypothesis)
            reward = float(np.clip(1.0 - np.tanh(3.0 * error), 0.0, 1.0))
            results.append((reward, error, hypothesis))
        return results
