#!/usr/bin/env bash
set -euo pipefail
FOLD="${1:?usage: infer_and_score.sh F01 CKPT SPLIT OUT SEED}"
CKPT="${2:?}"
SPLIT="${3:?}"
OUT="${4:?}"
SEED="${5:-12000}"
REL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_BASE="${DATA_BASE:-$(cd "$REL/../../.." && pwd)}"
PYBIN="${PYBIN:-$DATA_BASE/conda_envs/seedvc/bin/python}"
MAN="$REL/../../datasets/TORGO/loso/severe/$FOLD/$SPLIT.jsonl"
PROMPT_JSON="$REL/../../datasets/TORGO/loso/severe/fixed_piper_reference.json"
PROMPT=$($PYBIN -c "import json;print(json.load(open('$PROMPT_JSON'))['wav'])")
FRONT="$REL/../../checkpoints/torgo/loso/$FOLD/stage1_text"
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONPATH="$REL/src/common:$REL/src/stage2:$REL/src/inference:$DATA_BASE/CosyVoice:$DATA_BASE/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WHISPER_ROOT="${WHISPER_ROOT:-$DATA_BASE/hf_cache/xdg/whisper}"
export PATH="${FFMPEG_BIN_DIR:-$DATA_BASE/ffmpeg_bin}:$PATH"
export CODEC_LM_PROJECT_ROOT="$DATA_BASE/maskgct_whisper_s2a" CODEC_LM_DATA_ROOT="$DATA_BASE/maskgct_whisper_s2a"
cd "$REL/src/inference"
"$PYBIN" infer_full.py --ckpt "$CKPT" --manifest "$MAN" --out "$OUT" \
  --w2v_ckpt "$FRONT" --spk_emb_wav "$PROMPT" --seed "$SEED" \
  --cosy_root "$DATA_BASE/CosyVoice" --cosy_model "$DATA_BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --token_cache "${TOKEN_CACHE:-${CACHE_ROOT:-$REL/.cache}/loso/$FOLD/cosyvoice_token_cache_v6}" \
  --speech_sampling 25
"$PYBIN" "$REL/src/evaluation/whisper_wer_torgo.py" "$OUT" --references "$MAN" --whisper_model medium | tee "$OUT/wer.log"
