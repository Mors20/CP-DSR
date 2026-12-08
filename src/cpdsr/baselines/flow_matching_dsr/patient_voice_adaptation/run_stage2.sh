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

AUTODL=${CPDSR_RUNTIME}
ROOT=$AUTODL/CP-DSR
BASE=$ROOT/baselines/flow_matching_dsr
HERE=$BASE/patient_voice_adaptation
OUT=$HERE/runs/stage2_mixed_patient_voice
PY=${PYTHON:-$AUTODL/conda_envs/seedvc/bin/python}
UNITS=$HERE/manifests/train_units_mixed_patient_voice.jsonl
INIT=${INIT:-$ROOT/checkpoints/shared/flow_matching/pretrained.pt}
: "${GPU_IDS:?Set GPU_IDS to three available GPUs (comma-separated)}"
IFS=, read -r -a TRAIN_GPUS <<< "$GPU_IDS"
[[ ${#TRAIN_GPUS[@]} -eq 3 ]] || { echo 'This recipe requires three GPUs to preserve the effective batch' >&2; exit 2; }
test -f "$INIT"
test -f "$UNITS"
"$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$ROOT/protocols/torgo_utterance/train.jsonl" "$UNITS"

mkdir -p "$OUT/ckpts"
exec 9>"$OUT/.train.lock"
flock -n 9 || exit 75
STATE=(--init_model "$INIT")
[[ -s "$OUT/ckpts/last.pt" ]] && STATE=(--resume "$OUT/ckpts/last.pt")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CUDA_VISIBLE_DEVICES="$GPU_IDS" "$PY" -m torch.distributed.run --standalone --nproc_per_node=3 \
  "$BASE/train_stage1.py" --units "$UNITS" --out "$OUT" \
  --target_key tgt --include_torgo --objective full_generation \
  --max_steps 0 --warmup_steps 10000 --lr 1e-5 \
  --batch_size 4 --grad_accum 8 --num_workers 8 --max_frames 0 \
  --save_every 2000 --log_every 20 "${STATE[@]}"
