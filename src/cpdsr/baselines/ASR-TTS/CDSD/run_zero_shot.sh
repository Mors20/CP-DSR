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
BASE=${CPDSR_RUNTIME}
P=$BASE/CP-DSR; B=$P/baselines/ASR-TTS/CDSD; EXP=$P/experiments/CDSD_CosyVoice
PY=$BASE/conda_envs/seedvc/bin/python; M=$P/protocols/cdsd/dev.jsonl
W=$P/baselines/ASR-TTS/checkpoints/whisper_medium_base; V=$P/assets/piper/zh_CN-chaowen-medium/zh_CN-chaowen-medium.onnx
mkdir -p "$B/zero_shot"; export CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1
"$PY" "$B/scripts/run_whisper_asr_cdsd.py" --manifest "$M" --out "$B/zero_shot/asr.jsonl" --cache "$W"
"$PY" "$B/scripts/run_piper_tts_cdsd.py" --asr "$B/zero_shot/asr.jsonl" --out "$B/zero_shot/recon" --model "$V"
export PYTHONPATH="$EXP/wenet_env/lib/python3.10/site-packages:${PYTHONPATH:-}"
"${CPDSR_RUNTIME}/conda_envs/wenet/bin/python" "$EXP/score_wenet_cer.py" --metadata "$B/zero_shot/recon/metadata.jsonl" --out "$B/zero_shot/cer.json" --experiment_root "$EXP"
touch "$B/zero_shot/COMPLETE"
