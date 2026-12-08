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
PHASE=${1:?base, train, or infer}
GPU=${2:?GPU}
BASE=${CPDSR_RUNTIME}
P=$BASE/CP-DSR
A=$P/baselines/ASR-TTS
ROOT=$A/CDSD/cosyvoice
CV=$BASE/CosyVoice
MODEL=$BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B
CKPT=$P/checkpoints/cdsd/asr_tts/cosyvoice_sft
PY=$BASE/conda_envs/seedvc/bin/python
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$A/LOSO/deepspeed_shim:$CV:$CV/third_party/Matcha-TTS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HOME=$BASE/hf_cache TMPDIR=/tmp
mkdir -p "$ROOT/logs" "$CKPT/llm"
evaluate() {
  "$PY" "$ROOT/evaluate.py" --project "$P" --predictions "$1" --model "$2" --out "$3"
}
if [[ "$PHASE" == base ]]; then
  evaluate "$ROOT/data/zero_shot.jsonl" "$MODEL" "$ROOT/results/zero_shot"
  evaluate "$ROOT/data/finetuned.jsonl" "$MODEL" "$ROOT/results/asr_finetuned"
elif [[ "$PHASE" == train ]]; then
  "$PY" "$ROOT/prepare.py" --project "$P" --parquet
    INIT=$("$PY" "$A/LOSO/cosyvoice_sft_v2/checkpoints.py" latest --base "$MODEL" --ckpt "$CKPT")
    {
      "$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
        "$CV/cosyvoice/bin/train.py" --train_engine torch_ddp \
        --config "$ROOT/data/cosyvoice2_sft.yaml" \
        --train_data "$ROOT/data/train/parquet/data.list" --cv_data "$ROOT/data/dev/parquet/data.list" \
        --qwen_pretrain_path "$MODEL/CosyVoice-BlankEN" --onnx_path "$MODEL" \
        --model llm --checkpoint "$INIT" --model_dir "$CKPT/llm" \
        --tensorboard_dir "$CKPT/llm/tensorboard" --ddp.dist_backend nccl \
        --num_workers 2 --prefetch 4 --pin_memory --use_amp
    }
elif [[ "$PHASE" == infer ]]; then
  : "${TTS_MODEL:?set TTS_MODEL to an explicit CosyVoice model directory}"
  evaluate "$ROOT/data/finetuned.jsonl" "$TTS_MODEL" "$ROOT/results/asr_tts_finetuned"
else
  exit 2
fi
touch "$ROOT/${PHASE}_COMPLETE"
