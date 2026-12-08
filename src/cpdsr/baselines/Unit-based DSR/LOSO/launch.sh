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
L="$ROOT/CP-DSR/baselines/Unit-based DSR/LOSO"
for spec in F01:0 M01:1 M02:3 M04:4; do
  fold=${spec%%:*}; gpu=${spec##*:}
  pgrep -af "$L/watch_fold.sh $fold " >/dev/null && continue
  mkdir -p "$L/logs/$fold"
  setsid nohup bash "$L/watch_fold.sh" "$fold" "$gpu" \
    > "$L/logs/$fold/nohup.log" 2>&1 < /dev/null &
  echo $! > "$L/logs/$fold/watchdog.pid"
  echo "launched $fold gpu=$gpu pid=$!"
done
