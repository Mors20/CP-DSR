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

E="$CPDSR_RUNTIME/CP-DSR/experiments/CDSD_CosyVoice"
ENV="$CPDSR_RUNTIME/conda_envs/wenet"
COMMIT=a54b90bc768679bd4217e4c7765c0671fbfb3a7a

if [[ ! -x "$ENV/bin/python" ]]; then
  "$CPDSR_RUNTIME/conda_envs/seedvc/bin/python" -m venv --system-site-packages "$ENV"
fi
"$ENV/bin/python" -m pip install "git+https://github.com/wenet-e2e/wenet.git@$COMMIT"
HOME="$E/wenet_home" "$ENV/bin/python" -c 'import wenet; wenet.load_model("wenetspeech")'
touch "$E/WENET_INSTALLED"
