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
L=$ROOT/CP-DSR/baselines/flow_matching_dsr_paperfaithful_v2/LOSO
test -s "$L/artifacts/F01/train_units.jsonl"
test -s "$L/artifacts/F01/test_units.jsonl"
test -s "$L/artifacts/F01/train_audit.json"
mkdir -p "$L/logs/F01"
if ! pgrep -af "$L/watch_fold.sh F01 " >/dev/null; then
  setsid nohup bash "$L/watch_fold.sh" F01 6,7 \
    > "$L/logs/F01/nohup.log" 2>&1 < /dev/null &
  echo $! > "$L/logs/F01/watchdog.pid"
  echo "launched F01 gpus=6,7 pid=$!"
fi
