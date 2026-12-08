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
A=$ROOT/CP-DSR/baselines/ASR-TTS
mkdir -p "$A/logs/loso/sft_prep"
setsid nohup bash -c "bash '$A/LOSO/prepare_cosyvoice_sft_fold.sh' F01 6 && bash '$A/LOSO/prepare_cosyvoice_sft_fold.sh' M02 6" \
  > "$A/logs/loso/sft_prep/gpu6.log" 2>&1 < /dev/null & echo $! > "$A/logs/loso/sft_prep/gpu6.pid"
setsid nohup bash -c "bash '$A/LOSO/prepare_cosyvoice_sft_fold.sh' M01 7 && bash '$A/LOSO/prepare_cosyvoice_sft_fold.sh' M04 7" \
  > "$A/logs/loso/sft_prep/gpu7.log" 2>&1 < /dev/null & echo $! > "$A/logs/loso/sft_prep/gpu7.pid"
