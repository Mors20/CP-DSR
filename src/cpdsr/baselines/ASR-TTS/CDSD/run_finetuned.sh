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
PY=$BASE/conda_envs/seedvc/bin/python; TR=$P/protocols/cdsd/train.jsonl
DV=$P/protocols/cdsd/dev.jsonl; W=$P/baselines/ASR-TTS/checkpoints/whisper_medium_base
V=$P/assets/piper/zh_CN-chaowen-medium/zh_CN-chaowen-medium.onnx; C=$B/checkpoints/whisper_medium_cdsd_lora
mkdir -p "$C" "$B/finetuned"; export CUDA_VISIBLE_DEVICES=6 HF_HUB_OFFLINE=1
case ${PHASE:?set PHASE=train or eval} in
train) exec "$PY" "$B/scripts/train_whisper_lora_cdsd.py" --train_manifest "$TR" --output_dir "$C" --download_root "$W" --updates 0 --batch_size 4 --grad_accum 4 --learning_rate 1e-4 --warmup_updates 100 --save_every 250 --recovery_every 50 --seed 20260818 ;;
eval) ;;
*) exit 2 ;;
esac
"$PY" "$B/scripts/run_whisper_asr_cdsd.py" --manifest "$DV" --out "$B/finetuned/asr.jsonl" --cache "$W" --adapter "$C/last"
"$PY" "$B/scripts/run_piper_tts_cdsd.py" --asr "$B/finetuned/asr.jsonl" --out "$B/finetuned/recon" --model "$V"
export PYTHONPATH="$EXP/wenet_env/lib/python3.10/site-packages:${PYTHONPATH:-}"
"${CPDSR_RUNTIME}/conda_envs/wenet/bin/python" "$EXP/score_wenet_cer.py" --metadata "$B/finetuned/recon/metadata.jsonl" --out "$B/finetuned/cer.json" --experiment_root "$EXP"
touch "$B/finetuned/COMPLETE"
