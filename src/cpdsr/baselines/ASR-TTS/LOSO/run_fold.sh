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

FOLD=${1:?usage: run_fold.sh <F01|M01|M02|M04> <gpu>}
GPU=${2:?usage: run_fold.sh <F01|M01|M02|M04> <gpu>}
case "$FOLD" in F01|M01|M02|M04) ;; *) echo "invalid fold: $FOLD" >&2; exit 2;; esac

P=${CP_DSR_ROOT:-${CPDSR_RUNTIME}/CP-DSR}
A=$P/baselines/ASR-TTS
DATA=$P/datasets/TORGO/loso/severe/$FOLD
TRAIN=$DATA/train_stage3.jsonl
TEST=$DATA/test.jsonl
CKPT=$P/checkpoints/torgo/loso/$FOLD/asr_tts/whisper_medium_lora
RUN=$A/results/loso/$FOLD/finetuned
LOG=$A/logs/loso/$FOLD
PYTHON=${PYTHON:-${CPDSR_RUNTIME}/conda_envs/seedvc/bin/python}

mkdir -p "$CKPT" "$RUN" "$LOG"
[[ -s "$TRAIN" && -s "$TEST" ]] || { echo "missing LOSO manifest" >&2; exit 3; }

echo "[$(date -Is)] fold=$FOLD gpu=$GPU phase=train rows=$(wc -l < "$TRAIN")"
case ${PHASE:?set PHASE=train or eval} in
train) exec env MANIFEST=$TRAIN PYTHON=$PYTHON bash "$A/scripts/piper/train.sh" "$GPU" "$CKPT/training" ;;
eval) ;;
*) exit 2 ;;
esac

echo "[$(date -Is)] fold=$FOLD gpu=$GPU phase=test rows=$(wc -l < "$TEST")"
MANIFEST=$TEST ADAPTER=$CKPT/training/last PYTHON=$PYTHON \
  bash "$A/scripts/piper/run_inference.sh" lora "$GPU" "$RUN"

md5sum "$CKPT/training/last/adapter.pt" > "$CKPT/final.md5"
printf 'fold=%s\ncheckpoint=%s\ncompleted=%s\n' \
  "$FOLD" "$CKPT/training/last" "$(date -Is)" > "$RUN/COMPLETE"
echo "[$(date -Is)] fold=$FOLD complete"
