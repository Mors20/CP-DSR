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
L=$A/LOSO/cosyvoice_sft_v2
mkdir -p "$A/logs/loso/cosyvoice_sft_v2"
for gpu in 2 5; do
  if [[ $gpu == 2 ]]; then folds=(F01 M02); else folds=(M01 M04); fi
  pidfile=$A/logs/loso/cosyvoice_sft_v2/gpu${gpu}.pid
  if [[ -s "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null && \
     tr '\0' ' ' < "/proc/$(cat "$pidfile")/cmdline" | grep -Fq "$L/watch_queue.sh $gpu"; then
    echo "gpu=$gpu queue already running pid=$(cat "$pidfile")"
    continue
  fi
  setsid nohup bash "$L/watch_queue.sh" "$gpu" "${folds[@]}" \
    > "$A/logs/loso/cosyvoice_sft_v2/gpu${gpu}.log" 2>&1 < /dev/null &
  echo "$!" > "$pidfile"
  echo "gpu=$gpu queue_pid=$! folds=${folds[*]}"
done
