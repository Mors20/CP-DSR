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
P=$BASE/CP-DSR; E=$P/backbones/CosyVoice/datasets/CDSD; M=$P/datasets/CDSD/manifests_piper
PY=$BASE/conda_envs/seedvc/bin/python; DATA=$BASE/maskgct_whisper_s2a
OUT=${OUT:-$P/outputs/cdsd_stage2}
CACHE=$BASE/caches/cosyvoice_token_cache_cdsd_piper
: "${GPU_LIST:?set GPU_LIST to two comma-separated idle GPU ids}"
[[ $(awk -F, '{print NF}' <<<"$GPU_LIST") -eq 2 ]]
mkdir -p "$OUT" "$BASE/jtmp"
export CUDA_VISIBLE_DEVICES=$GPU_LIST OMP_NUM_THREADS=8
export PYTHONPATH=$P/backbones/CosyVoice/src/common:$E:$BASE/CosyVoice:$BASE/CosyVoice/third_party/Matcha-TTS
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 HF_HOME=$BASE/hf_cache TRANSFORMERS_CACHE=$BASE/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CODEC_LM_PROJECT_ROOT=$P CODEC_LM_DATA_ROOT=$DATA TMPDIR=$BASE/jtmp
cd "$E"
"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 train_stage2_A_zh.py \
  --lora_r 32 --lora_alpha 64 --gen_ctc_weight 0.5 --gen_ctc_ramp_steps 1000 \
  --speech_weight 1.0 --compress frame_average --text_case natural --frontend wav2vec \
  --w2v_ckpt "${FRONTEND:-$_cpdsr_here/checkpoints/cdsd/stage1_text}" \
  --init_ckpt "$DATA/ckpt_prefix_base/init_adapt.pt" \
  --cosy_root "$BASE/CosyVoice" --cosy_model "$DATA/pretrained_models/CosyVoice2-0.5B" \
  --manifest "$M/pairs_train_cdsd_piper.jsonl" --val_manifest "$M/pairs_dev_cdsd_piper.jsonl" \
  --token_cache "$CACHE" --trust_manifest --warmup 1000 --eval_every 2000 --log_every 50 \
  --steps "${STEPS:-0}" --milestone_every 2000 --sample_every 500 --max_tokens 16000 --max_bsz 24 \
  --resume --out "$OUT"
touch "$OUT/STAGE2_COMPLETE"
