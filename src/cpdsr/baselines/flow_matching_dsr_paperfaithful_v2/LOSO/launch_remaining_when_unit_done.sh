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
P=$ROOT/CP-DSR
FLOW=$P/baselines/flow_matching_dsr_paperfaithful_v2/LOSO
UNIT=$P/baselines/Unit-based\ DSR/LOSO
LOG=$FLOW/logs/remaining_allocator.log

mkdir -p "$FLOW/logs"
echo "[$(date -Is)] allocator started; waiting for all Unit-Based folds" >> "$LOG"

while true; do
  ready=1
  for fold in F01 M01 M02 M04; do
    [[ -s "$UNIT/results/$fold/COMPLETE" ]] || ready=0
  done
  [[ $ready -eq 1 ]] && break
  sleep 300
done

echo "[$(date -Is)] Unit-Based folds complete; launching remaining Flow folds" >> "$LOG"
for spec in M01:0 M02:1 M04:3,4; do
  fold=${spec%%:*}
  gpus=${spec#*:}
  [[ -s "$FLOW/results/$fold/COMPLETE" ]] && continue
  if pgrep -af "$FLOW/watch_fold.sh $fold " >/dev/null; then
    echo "[$(date -Is)] fold=$fold already watched" >> "$LOG"
    continue
  fi
  mkdir -p "$FLOW/logs/$fold"
  setsid nohup bash "$FLOW/watch_fold.sh" "$fold" "$gpus" \
    > "$FLOW/logs/$fold/watchdog.stdout" 2>&1 < /dev/null &
  echo "[$(date -Is)] fold=$fold gpus=$gpus watchdog_pid=$!" >> "$LOG"
done

