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
BASE=${CPDSR_RUNTIME}; P=$BASE/CP-DSR
F=$P/baselines/flow_matching_dsr_paperfaithful_v2; R=$F/CDSD; OLD=$BASE/maskgct_whisper_s2a/baselines/flow_matching_dsr_paperfaithful_v2
PY=$BASE/conda_envs/seedvc/bin/python; TR=$P/protocols/cdsd/train.jsonl; DV=$P/protocols/cdsd/dev.jsonl
mkdir -p "$R/units" "$R/checkpoints"; export CUDA_VISIBLE_DEVICES=6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE=$BASE/maskgct_whisper_s2a/hf_cache/transformers
cp -n "$OLD/units_wavlm_l21_k512_libri_no_vad_16k_fixed/wavlm_large_l21_k512.joblib" "$R/units/"
if [[ ! -s "$R/units/train_units.jsonl" || ! -s "$R/units/valid_units.jsonl" ]]; then
 "$PY" "$F/extract_wavlm_l21_units.py" --train_manifest "$TR" --val_manifest "$DV" --out_dir "$R/units" --model_id microsoft/wavlm-large --layer 21 --k 512 --device cuda:0 --no_vad --convert_only --split both --inference_batch_size 4 --load_workers 8
fi
"$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$TR" "$R/units/train_units.jsonl"
"$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$DV" "$R/units/valid_units.jsonl"
STATE=(--init_model "$OLD/stage1_libri_same_audio_16k_fixed/ckpts/model.pt")
[[ -s "$R/checkpoints/ckpts/last.pt" ]] && STATE=(--resume "$R/checkpoints/ckpts/last.pt")
"$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
 "$F/train_stage1.py" --units "$R/units/train_units.jsonl" --out "$R/checkpoints" --target_key tgt --include_torgo --objective full_generation --max_steps 0 --warmup_steps 10000 --lr 1e-5 --batch_size 4 --grad_accum 8 --num_workers 8 --max_frames 0 --save_every 2000 --log_every 20 "${STATE[@]}"
touch "$R/COMPLETE"
