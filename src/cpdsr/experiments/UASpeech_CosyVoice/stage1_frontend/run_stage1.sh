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
D=${CPDSR_RUNTIME}/maskgct_whisper_s2a          # data/ckpt root (UNCHANGED)
REL=${CPDSR_RUNTIME}/CP-DSR/experiments/UASpeech_CosyVoice                     # release code root
PY=${CPDSR_RUNTIME}/conda_envs/seedvc/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=${CPDSR_RUNTIME}/jtmp


mkdir -p "$TMPDIR"
exec "$PY" "$REL/stage1_frontend/train_stage1_wavlm_ctc.py" \
  --out "${OUT:?Set the Stage 1 output directory}" \
  --train_manifest "${CPDSR_RUNTIME}/CP-DSR/protocols/uaspeech/train.jsonl" \
  --val_manifest "${CPDSR_RUNTIME}/CP-DSR/protocols/uaspeech/dev.jsonl" \
  --max_steps 0 \
  --resume
