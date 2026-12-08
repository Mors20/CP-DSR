"""Chinese content reward using CosyVoice decoding and selectable ASR judges."""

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
import librosa
import numpy as np
import soundfile as sf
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


def pinyin_wer(ref, hyp):
    """Official CosyVoice-style Mandarin content error with lexical tones."""
    from pypinyin import Style, lazy_pinyin

    ref, hyp = norm_zh(ref), norm_zh(hyp)
    ref_tokens = lazy_pinyin(ref, style=Style.TONE3, tone_sandhi=True,
                             neutral_tone_with_five=True)
    hyp_tokens = lazy_pinyin(hyp, style=Style.TONE3, tone_sandhi=True,
                             neutral_tone_with_five=True)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return float(jiwer.wer(" ".join(ref_tokens), " ".join(hyp_tokens)))


class OfficialPinyinWER:
    """The text normalization and pinyin WER used by CosyVoice2 GRPO."""
    def __init__(self, cache_dir):
        from tn.chinese.normalizer import Normalizer as ZhNormalizer
        self.normalizer = ZhNormalizer(
            cache_dir=cache_dir,
            remove_erhua=False,
            remove_interjections=False,
            remove_puncts=True,
            overwrite_cache=True,
        )

    def __call__(self, ref, hyp):
        from pypinyin import Style, lazy_pinyin
        ref = self.normalizer.normalize(str(ref)).lower()
        hyp = self.normalizer.normalize(str(hyp)).lower()
        ref_tokens = lazy_pinyin(ref, style=Style.TONE3, tone_sandhi=True,
                                 neutral_tone_with_five=True)
        hyp_tokens = lazy_pinyin(hyp, style=Style.TONE3, tone_sandhi=True,
                                 neutral_tone_with_five=True)
        if not ref_tokens:
            return 0.0 if not hyp_tokens else 1.0
        return float(jiwer.wer(" ".join(ref_tokens), " ".join(hyp_tokens)))


def load_audio(path):
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
    return np.asarray(audio, dtype=np.float32)


class WeNetClient:
    def __init__(self, device="cpu"):
        root = os.environ["CDSD_EXPERIMENT_ROOT"]
        python = os.environ.get("WENET_PY", os.path.join(root, "wenet_env", "bin", "python"))
        worker = os.path.join(root, "wenet_asr_worker.py")
        env = os.environ.copy(); env["HOME"] = os.path.join(root, "wenet_home")
        env["WENET_DEVICE"] = device
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        log_path = os.path.join(root, "logs", f"wenet_worker_{env.get('RANK', '0')}_{os.getpid()}.log")
        self.error_log = open(log_path, "ab", buffering=0)
        self.proc = subprocess.Popen([python, worker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.error_log, text=True, bufsize=1, env=env)
        ready = self.proc.stdout.readline()
        if not ready or not _cpdsr_json_loads(ready).get("ready"):
            raise RuntimeError(f"WeNet worker failed; inspect {log_path}")

    def transcribe_many(self, paths):
        self.proc.stdin.write(json.dumps({"paths": paths}, ensure_ascii=False) + "\n"); self.proc.stdin.flush()
        response = _cpdsr_json_loads(self.proc.stdout.readline())
        if "error" in response:
            raise RuntimeError(response.get("trace") or response.get("message"))
        return response["hyps"]

    def close(self):
        try: self.proc.terminate()
        except Exception: pass
        self.error_log.close()


class WhisperClient:
    def __init__(self, model_name, device):
        import whisper
        root = os.environ.get("WHISPER_DOWNLOAD_ROOT", os.path.expanduser("~/.cache/whisper"))
        self.device = device
        self.model = whisper.load_model(model_name, device=device, download_root=root)

    def transcribe_many(self, paths):
        return [self.model.transcribe(load_audio(path), language="zh", task="transcribe", temperature=0,
                condition_on_previous_text=False, fp16=self.device.startswith("cuda"), verbose=False)["text"]
                for path in paths]

    def close(self):
        pass


class SenseVoiceOfficialClient:
    """The exact ASR model and decoding options used by CosyVoice2 GRPO."""
    def __init__(self, device):
        from omnisense.models import OmniSenseVoiceSmall
        device_id = int(str(device).split(":")[-1]) if str(device).startswith("cuda:") else 0
        self.model = OmniSenseVoiceSmall(
            "iic/SenseVoiceSmall", quantize=False, device_id=device_id
        )

    def transcribe_many(self, paths):
        wavs = [load_audio(path) for path in paths]
        results = self.model.transcribe_single_batch(
            wavs, language="zh", textnorm="woitn"
        )
        return [result.text for result in results]

    def close(self):
        pass


class ContentReward:
    def __init__(self, cosy_model, cosy_root, dev="cuda", asr="wenetspeech", fp16=True,
                 metric="pinyin_wer", asr_device=None):
        sys.path.insert(0, cosy_root)
        from cosyvoice.cli.cosyvoice import CosyVoice2
        self.cosy = CosyVoice2(cosy_model, fp16=fp16)
        self.cosy.model.llm = None
        self.temp_dir = tempfile.mkdtemp(prefix="cdsd_rl_reward_")
        judge = str(asr).lower()
        if judge in {"wenetspeech", "wenet"}:
            self.asr = WeNetClient(asr_device or dev)
        elif judge in {"sensevoice", "sensevoice_official"}:
            self.asr = SenseVoiceOfficialClient(dev)
        else:
            self.asr = WhisperClient(judge, dev)
        metrics = {"cer": cer, "pinyin_wer": pinyin_wer}
        if metric == "official_pinyin_wer":
            self.error_fn = OfficialPinyinWER(os.path.join(self.temp_dir, "tn_cache"))
        elif metric in metrics:
            self.error_fn = metrics[metric]
        else:
            raise ValueError(f"unsupported reward metric: {metric}")
        self.metric_name = metric

    def __del__(self):
        if getattr(self, "asr", None) is not None: self.asr.close()

    @torch.no_grad()
    def score_one(self, speech_ids, emb_wav, gt_text):
        return self.score_group([speech_ids], emb_wav, gt_text)[0]

    @torch.no_grad()
    def score_group(self, candidates, emb_wav, gt_text):
        paths, indices = [], []
        for index, token_ids in enumerate(candidates):
            if not token_ids:
                indices.append(None); continue
            path = os.path.join(self.temp_dir, f"cand_{os.getpid()}_{index}.wav")
            decode_tokens(self.cosy, token_ids, emb_wav, path)
            paths.append(path); indices.append(len(paths) - 1)
        hypotheses = self.asr.transcribe_many(paths) if paths else []
        results = []
        for index in indices:
            if index is None:
                results.append((0.0, 1.0, "")); continue
            hypothesis = hypotheses[index]
            error = self.error_fn(gt_text, hypothesis)
            reward = float(np.clip(1.0 - np.tanh(3.0 * error), 0.0, 1.0))
            results.append((reward, error, hypothesis))
        return results
