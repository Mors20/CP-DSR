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
P="$ROOT/CP-DSR"
E="$P/experiments/CDSD_CosyVoice"
M="$P/manifests_cdsd"
OUT="$P/checkpoints_cdsd/stage1_wavlm_ctc"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2,3}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$ROOT/hf_cache"
export TRANSFORMERS_CACHE="$ROOT/hf_cache/transformers"

PY="$ROOT/conda_envs/seedvc/bin/python"
cd "$E"
"$PY" -m torch.distributed.run --standalone --nproc_per_node=3 train_stage1_wavlm_ctc_zh.py \
  --train_manifest "$M/pairs_train_cdsd.jsonl" \
  --dev_manifest "$M/pairs_dev_cdsd.jsonl" \
  --out "$OUT" \
  --batch_size 4 --grad_accum 4 --workers 8 \
  --lr 3e-5 --warmup_steps 1000 --max_steps 0 --eval_steps 1000 \
  --resume
touch "$E/STAGE1_COMPLETE"
