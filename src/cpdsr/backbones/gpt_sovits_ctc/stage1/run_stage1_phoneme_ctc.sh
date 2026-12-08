#!/usr/bin/env bash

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

set -euo pipefail

ROOT=${CPDSR_RUNTIME}
R=$ROOT/CP-DSR
M=$ROOT/maskgct_whisper_s2a
CODE=$R/baselines/maskgct_phoneme_ctc_stage1
PY=$ROOT/conda_envs/seedvc/bin/python
OUT=${OUT:-$M/baselines/ckpt_wavlm_phoneme_ctc_torgo}
GPU=${GPU:-2}

export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0
export HF_HOME=$ROOT/hf_cache TRANSFORMERS_CACHE=$ROOT/hf_cache/transformers
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=${STAGE1_TMPDIR:-/tmp/gj_maskgct_ctc}

mkdir -p "$OUT/logs" "$TMPDIR"
exec "$PY" "$CODE/train_stage1_wavlm_phoneme_ctc.py" \
  --out "$OUT" \
  --train_manifest "$R/manifests_torgo_phoneme/pairs_train_os_filt04.jsonl" \
  --val_manifest "$R/manifests_torgo_phoneme/pairs_val_filt04.jsonl" \
  --phone_vocab "$ROOT/Amphion/models/tts/maskgct/g2p/g2p/vocab.json" \
  --bs "${BS:-8}" \
  --accum "${ACCUM:-2}" \
  --lr "${LR:-3e-5}" \
  --max_steps "${MAX_STEPS:-0}" \
  --warmup "${WARMUP:-1000}" \
  --eval_steps "${EVAL_STEPS:-1000}" \
  --workers "${WORKERS:-16}" \
  --val_limit "${VAL_LIMIT:-0}" \
  --resume \
  "$@"
