"""Path configuration for the migrated Codec-LM / VALL-E adapter experiment.

Defaults prefer the new shared locations requested for migration, while falling
back to the original AutoDL layout so the old container remains runnable.
Override any path with the matching environment variable when needed.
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

import os

NEW_CODE_BASE = os.environ.get("CODEC_LM_CODE_BASE", _cpdsr_path('CP-DSR'))
NEW_DATA_ROOT = os.environ.get("CODEC_LM_DATA_ROOT", _cpdsr_path('maskgct_whisper_s2a/'))
DATA_ROOT_ENV = os.environ.get("CODEC_LM_DATA_ROOT")
AMPHION_ROOT_ENV = os.environ.get("AMPHION_ROOT")

OLD_TMP = _cpdsr_path('')
OLD_PROJECT_ROOT = os.path.join(OLD_TMP, "maskgct_whisper_s2a")
OLD_AMPHION_ROOT = os.path.join(OLD_TMP, "Amphion")
OLD_MASKGCT_CKPT_DIR = os.path.join(OLD_TMP, "maskgct_ckpts")
OLD_WHISPER_ROOT = os.path.join(OLD_TMP, "WhisperSpeech_s2s", "hf_cache", "openai_whisper")


def first_existing(*paths):
    for path in paths:
        if path and os.path.exists(path):
            return path
    return paths[0]


PROJECT_ROOT = os.environ.get(
    "CODEC_LM_PROJECT_ROOT",
    first_existing(os.path.join(NEW_CODE_BASE, "maskgct_whisper_s2a"),
                   os.path.dirname(os.path.abspath(__file__)),
                   OLD_PROJECT_ROOT),
)
AMPHION_ROOT = AMPHION_ROOT_ENV or first_existing(os.path.join(NEW_CODE_BASE, "Amphion"), OLD_AMPHION_ROOT)
DATA_ROOT = DATA_ROOT_ENV or first_existing(NEW_DATA_ROOT, OLD_TMP)

if DATA_ROOT_ENV:
    _default_valle_ckpt_dir = os.path.join(DATA_ROOT, "valle_ckpts")
    _default_piper_tgt_dir = os.path.join(DATA_ROOT, "piper_tgt")
    _default_maskgct_ckpt_dir = os.path.join(DATA_ROOT, "maskgct_ckpts")
    _default_whisper_root = os.path.join(DATA_ROOT, "WhisperSpeech_s2s", "hf_cache", "openai_whisper")
    _default_claris_root = os.path.join(DATA_ROOT, "claris_torgo_work_ttds", "u2u",
                                        "s2ut_abnormal2pseudo_km1000_transcript_ctc")
else:
    _default_valle_ckpt_dir = first_existing(os.path.join(DATA_ROOT, "valle_ckpts"),
                                             os.path.join(PROJECT_ROOT, "valle_ckpts"),
                                             os.path.join(OLD_PROJECT_ROOT, "valle_ckpts"))
    _default_piper_tgt_dir = first_existing(os.path.join(DATA_ROOT, "piper_tgt"),
                                            os.path.join(PROJECT_ROOT, "piper_tgt"),
                                            os.path.join(OLD_PROJECT_ROOT, "piper_tgt"))
    _default_maskgct_ckpt_dir = first_existing(os.path.join(DATA_ROOT, "maskgct_ckpts"),
                                               OLD_MASKGCT_CKPT_DIR)
    _default_whisper_root = first_existing(os.path.join(DATA_ROOT, "WhisperSpeech_s2s", "hf_cache",
                                                       "openai_whisper"),
                                           OLD_WHISPER_ROOT)
    _default_claris_root = first_existing(os.path.join(DATA_ROOT, "claris_torgo_work_ttds", "u2u",
                                                       "s2ut_abnormal2pseudo_km1000_transcript_ctc"),
                                          os.path.join(OLD_TMP, "claris_torgo_work_ttds", "u2u",
                                                       "s2ut_abnormal2pseudo_km1000_transcript_ctc"))

VALLE_CKPT_DIR = os.environ.get("VALLE_CKPT_DIR", _default_valle_ckpt_dir)
PIPER_TGT_DIR = os.environ.get("PIPER_TGT_DIR", _default_piper_tgt_dir)
MASKGCT_CKPT_DIR = os.environ.get(
    "MASKGCT_CKPT_DIR",
    _default_maskgct_ckpt_dir,
)
WHISPER_ROOT = os.environ.get(
    "WHISPER_ROOT",
    _default_whisper_root,
)
CLARIS_ROOT = os.environ.get(
    "CLARIS_ROOT",
    _default_claris_root,
)

ST_CFG = os.path.join(VALLE_CKPT_DIR, "config.json")
ST_CKPT = os.path.join(VALLE_CKPT_DIR, "SpeechTokenizer.pt")
AR_CKPT = os.path.join(VALLE_CKPT_DIR, "valle_ar.bin")
NAR_CKPT = os.path.join(VALLE_CKPT_DIR, "valle_nar.bin")
PAIRS_JSONL = os.path.join(PIPER_TGT_DIR, "pairs.jsonl")
LIBRI_ONLY_JSONL = os.path.join(PIPER_TGT_DIR, "libri_only.jsonl")
if DATA_ROOT_ENV:
    STANDARD_TESTSET = os.path.join(DATA_ROOT, "standard_testset.jsonl")
    ADAPTER_CKPT_DIR = os.path.join(DATA_ROOT, "ckpt_adapter_valle")
    AR_CTC_CKPT_DIR = os.path.join(DATA_ROOT, "ckpt_ar_ctc")
else:
    STANDARD_TESTSET = first_existing(os.path.join(DATA_ROOT, "standard_testset.jsonl"),
                                      os.path.join(PROJECT_ROOT, "standard_testset.jsonl"),
                                      os.path.join(OLD_PROJECT_ROOT, "standard_testset.jsonl"))
    ADAPTER_CKPT_DIR = first_existing(os.path.join(DATA_ROOT, "ckpt_adapter_valle"),
                                      os.path.join(PROJECT_ROOT, "ckpt_adapter_valle"),
                                      os.path.join(OLD_PROJECT_ROOT, "ckpt_adapter_valle"))
    AR_CTC_CKPT_DIR = first_existing(os.path.join(DATA_ROOT, "ckpt_ar_ctc"),
                                     os.path.join(PROJECT_ROOT, "ckpt_ar_ctc"),
                                     os.path.join(OLD_PROJECT_ROOT, "ckpt_ar_ctc"))
if AMPHION_ROOT_ENV:
    PROMPT_WAV = os.path.join(AMPHION_ROOT, "egs", "tts", "VALLE_V2", "example.wav")
else:
    PROMPT_WAV = first_existing(
        os.path.join(AMPHION_ROOT, "egs", "tts", "VALLE_V2", "example.wav"),
        os.path.join(OLD_AMPHION_ROOT, "egs", "tts", "VALLE_V2", "example.wav"),
    )
