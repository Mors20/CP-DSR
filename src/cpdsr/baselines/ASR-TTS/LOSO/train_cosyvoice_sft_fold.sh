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
FOLD=${1:?fold required}; GPU=${2:?gpu required}
ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR; A=$P/baselines/ASR-TTS; CV=$ROOT/CosyVoice
BASE=$ROOT/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B
DATA=$A/cache/loso_cosyvoice_sft/$FOLD
CKPT=$P/checkpoints/torgo/loso/$FOLD/asr_tts/cosyvoice_sft
PY=$ROOT/conda_envs/seedvc/bin/python
mkdir -p "$CKPT" "$A/logs/loso/$FOLD/cosyvoice_sft"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$A/LOSO/deepspeed_shim:$CV:$CV/third_party/Matcha-TTS
export HF_HOME=$A/cache/huggingface XDG_CACHE_HOME=$A/cache/xdg
# Python multiprocessing creates AF_UNIX sockets below TMPDIR; the CPFS path is
# long enough to exceed Linux's 108-byte socket limit.
export TMPDIR=/tmp/cpdsr_cv_${FOLD}_$$
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

train_model() {
  local model=$1 out=$CKPT/$1
  mkdir -p "$out"
  local init=$BASE/$model.pt
  local latest candidate
  while IFS= read -r candidate; do
    [[ -n "$candidate" ]] || continue
    if $PY -c "import torch; torch.load('$candidate', map_location='cpu')" >/dev/null 2>&1; then
      latest=$candidate
      break
    fi
    rm -f "$candidate" "${candidate%.pt}.yaml"
  done < <(find "$out" -maxdepth 1 -name 'epoch_*_whole.pt' -type f | sort -Vr)
  [[ -n "${latest:-}" ]] && init=$latest
  $PY -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
    "$CV/cosyvoice/bin/train.py" --train_engine torch_ddp \
    --config "$DATA/cosyvoice2_sft.yaml" \
    --train_data "$DATA/train/parquet/data.list" \
    --cv_data "$DATA/dev/parquet/data.list" \
    --qwen_pretrain_path "$BASE/CosyVoice-BlankEN" --onnx_path "$BASE" \
    --model "$model" --checkpoint "$init" --model_dir "$out" \
    --tensorboard_dir "$out/tensorboard" --ddp.dist_backend nccl \
    --num_workers 2 --prefetch 20 --pin_memory --use_amp
}

train_model llm
