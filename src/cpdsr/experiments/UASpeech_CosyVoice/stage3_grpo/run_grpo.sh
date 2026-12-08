#!/bin/bash

# Resolve the configured runtime from this script's location.
_cpdsr_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_cpdsr_runtime=""
while [[ "$_cpdsr_here" != / ]]; do
  if [[ -f "$_cpdsr_here/.cpdsr-runtime.json" && -z "$_cpdsr_runtime" ]]; then
    _cpdsr_runtime="$_cpdsr_here"
  fi
  if [[ -f "$_cpdsr_here/config/assets.json" ]]; then break; fi
  _cpdsr_here="$(dirname "$_cpdsr_here")"
done
[[ -f "$_cpdsr_here/config/assets.json" ]] || { echo "Cannot locate CP-DSR release root" >&2; exit 2; }
CPDSR_RUNTIME="${CPDSR_RUNTIME:-${_cpdsr_runtime:-$_cpdsr_here/.runtime}}"
[[ "$CPDSR_RUNTIME" = /* ]] || CPDSR_RUNTIME="$_cpdsr_here/$CPDSR_RUNTIME"
export CPDSR_RUNTIME

set -e
REL=${CPDSR_RUNTIME}/CP-DSR/experiments/UASpeech_CosyVoice
D=${CPDSR_RUNTIME}/maskgct_whisper_s2a
B=${CPDSR_RUNTIME}
PY=$B/conda_envs/seedvc/bin/python

INIT_CKPT="${INIT_CKPT:?Set the Stage 2 model path}"
MANIFEST="${MANIFEST:-${CPDSR_RUNTIME}/CP-DSR/protocols/uaspeech/train_corpus.jsonl}"
OUT="${OUT:?Set the Stage 3 output directory}"
W2V_CKPT="${W2V_CKPT:?Set the Stage 1 frontend directory}"

cd "$REL/stage3_grpo"
export PYTHONPATH="$REL/stage3_grpo:$REL/inference:$REL/stage2_prefix:${CPDSR_RUNTIME}/CP-DSR/core:$B/CosyVoice:$B/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CODEC_LM_PROJECT_ROOT="$REL" CODEC_LM_DATA_ROOT="$D" TMPDIR=$B/jtmp

EXTRA=()
if [ -n "$W2V_CKPT" ]; then
  EXTRA+=(--w2v_ckpt "$W2V_CKPT")
fi
mkdir -p "$TMPDIR"
exec "$PY" rl_grpo.py \
  --init_ckpt "$INIT_CKPT" --out "$OUT" \
  --manifest "$MANIFEST" \
  --cosy_root "$B/CosyVoice" --cosy_model "$D/pretrained_models/CosyVoice2-0.5B" \
  --n 4 --temp 0.8 --top_p 0.95 --top_k 25 --lr 1e-5 \
  --utts_per_step 4 --max_ref_words 4 --steps 0 --reward_asr small \
  --save_every 250 --log_every 10 "${EXTRA[@]}" "$@"
