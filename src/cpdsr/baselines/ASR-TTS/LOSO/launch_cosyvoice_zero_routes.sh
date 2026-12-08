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
for spec in F01:0 M01:1 M02:3 M04:4; do
  fold=${spec%%:*}; gpu=${spec##*:}; log=$A/logs/loso/$fold/cosyvoice
  mkdir -p "$log"
  pgrep -af "watch_cosyvoice_zero_routes_fold.sh $fold " >/dev/null && continue
  setsid nohup bash "$A/LOSO/watch_cosyvoice_zero_routes_fold.sh" "$fold" "$gpu" \
    > "$log/nohup.log" 2>&1 < /dev/null &
  echo $! > "$log/watchdog.pid"
  echo "started $fold gpu=$gpu pid=$!"
done
