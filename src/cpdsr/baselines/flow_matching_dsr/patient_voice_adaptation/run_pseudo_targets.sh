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

SHARD=${1:?usage: run_pseudo_targets.sh SHARD GPU}
GPU=${2:?usage: run_pseudo_targets.sh SHARD GPU}
AUTODL=${CPDSR_RUNTIME}
ROOT=$AUTODL/CP-DSR
E=$AUTODL/TORGO_PATIENT_VOICE_EVAL
HERE=$ROOT/baselines/flow_matching_dsr/patient_voice_adaptation
CV=${CPDSR_RUNTIME}/CosyVoice
OUT=$HERE/pseudo_targets
PY=$AUTODL/conda_envs/seedvc/bin/python
GEN=$ROOT/baselines/ASR-TTS/scripts/cosyvoice/run_patient_conditioned_tts.py
MANIFEST=$ROOT/protocols/torgo_utterance/train_corpus.jsonl

mkdir -p "$OUT" "$E/logs"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH="$CV:$CV/third_party/Matcha-TTS:${PYTHONPATH:-}"
exec "$PY" "$GEN" \
  --input "$MANIFEST" --patient-refs "$HERE/all_train_refs.json" \
  --output-dir "$OUT" --cosy-root "$CV" \
  --cosy-model "$AUTODL/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --text-key text_norm --num-shards 6 --shard-id "$SHARD" --seed 20260904
