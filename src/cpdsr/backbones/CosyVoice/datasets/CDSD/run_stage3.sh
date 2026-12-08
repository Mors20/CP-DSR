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
P=$BASE/CP-DSR
D=$P/backbones/CosyVoice/datasets/CDSD
OUT=${OUT:-$P/outputs/cdsd_stage3}
PY=$BASE/conda_envs/seedvc/bin/python
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=${GPU_LIST:?set GPU_LIST to three GPU indices}
[[ $(awk -F, '{print NF}' <<<"$GPU_LIST") -eq 3 ]]
export PYTHONPATH="$P/backbones/CosyVoice/src/common:$P/backbones/CosyVoice/src/stage2:$P/backbones/CosyVoice/src/inference:$D:$BASE/CosyVoice:$BASE/CosyVoice/third_party/Matcha-TTS"
export CODEC_LM_PROJECT_ROOT=$P CODEC_LM_DATA_ROOT=$BASE/maskgct_whisper_s2a TMPDIR=$BASE/jtmp
export CDSD_EXPERIMENT_ROOT=$P/experiments/CDSD_CosyVoice
export WENET_PY=$BASE/conda_envs/wenet/bin/python
export WENET_MODEL_DIR=$_cpdsr_here/pretrained/wenetspeech
export HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$D"
"$PY" -m torch.distributed.run --nproc_per_node=3 --master_port=29631 rl_grpo_zh.py \
  --init_ckpt "${INIT_CKPT:-$_cpdsr_here/checkpoints/cdsd/cosyvoice/stage2/model.pt}" \
  --out "$OUT" --manifest "$P/protocols/cdsd/train.jsonl" \
  --cosy_root "$BASE/CosyVoice" \
  --cosy_model "$BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --group_size 4 --temp 0.8 --top_p 0.95 --top_k 25 --lr 1e-6 \
  --utts_per_step 4 --steps 0 --max_speech 560 \
  --reward_asr wenetspeech --reward_metric cer --reward_device cuda \
  --save_every 250 --log_every 5
