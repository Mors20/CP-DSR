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

# Stage-1 frontend: WavLM-large lowercase char-CTC, UASpeech "uaframe" recipe.
# Reproduces ckpt_wavlmctc_uaframe_m2 (the frontend used by stage-2 runs A and Dpure):
#   train = pairs_train_uaframe.jsonl  (UASpeech dysarthric+control, blocks B1+B3,
#           ALL mic channels, noisereduce audio, + LibriTTS-clean; built by
#           build_uaframe_manifest.py)
#   val   = pairs_val_uaframe_m2.jsonl (UASpeech dysarthric only, block B2, mic M2)
# Base model: ${CPDSR_RUNTIME}/models/wavlm-large (hardcoded as BASE in the trainer).
# The trainer is standalone (no project-internal imports) -> no PYTHONPATH needed.
set -e
D=${CPDSR_RUNTIME}/maskgct_whisper_s2a          # data/ckpt root (UNCHANGED)
REL=${CPDSR_RUNTIME}/CP-DSR                     # release code root
PY=${CPDSR_RUNTIME}/conda_envs/seedvc/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TMPDIR=${CPDSR_RUNTIME}/jtmp

# One-time manifest build (needs UASpeech noisereduce audio under
# ${CPDSR_RUNTIME}/UASpeech/nr_ext, the existing UA manifests in $D/piper_tgt,
# and $D/piper_tgt/pairs_train_libritts_only.jsonl). Uncomment to (re)build:
#   $PY "$REL/stage1_frontend/build_uaframe_manifest.py"

# OPERATOR NOTE: bs/accum/lr/warmup/eval_steps are left at the trainer defaults
# (8 / 2 / 3e-5 / 1000 / 1000). If you are warm-starting from a LibriTTS stage-1
# checkpoint instead of raw wavlm-large, add:  --init_from <ckpt_dir>
exec $PY "$REL/stage1_frontend/train_stage1_wavlm_ctc.py" \
  --out "$D/ckpt_wavlmctc_uaframe_m2" \
  --train_manifest "$D/piper_tgt/pairs_train_uaframe.jsonl" \
  --val_manifest "$D/piper_tgt/pairs_val_uaframe_m2.jsonl" \
  --max_steps 0 \
  --resume
