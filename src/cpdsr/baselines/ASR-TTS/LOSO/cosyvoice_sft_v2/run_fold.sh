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
FOLD=${1:?fold required}
GPU=${2:?gpu required}
PHASE=${3:?train or test}
ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR
A=$P/baselines/ASR-TTS
L=$A/LOSO/cosyvoice_sft_v2
CV=$ROOT/CosyVoice
BASE=$ROOT/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B
DATA=$A/cache/loso_cosyvoice_sft_v2/$FOLD
CKPT=$P/checkpoints/torgo/loso/$FOLD/asr_tts/cosyvoice_sft_v2
OUT=$A/results/loso/$FOLD/cosyvoice/asr_finetuned_tts_finetuned_v2
PY=$ROOT/conda_envs/seedvc/bin/python
PROMPT=$ROOT/LibriTTS/LibriTTS/train-clean-100/103/1241/103_1241_000000_000001.wav
PROMPT_TEXT='matthew Cuthbert is surprised'
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$A/LOSO/deepspeed_shim:$CV:$CV/third_party/Matcha-TTS
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_HOME=$A/cache/huggingface XDG_CACHE_HOME=$A/cache/xdg
export TMPDIR=/tmp/cv_sft_v2_${FOLD}_$$
mkdir -p "$TMPDIR" "$CKPT/llm" "$OUT"
trap 'rmdir "$TMPDIR" 2>/dev/null || true' EXIT

evaluate() {
  local model=$1 predictions=$2 output=$3
  local n
  n=$(wc -l < "$predictions")
  mkdir -p "$output/cosyvoice_recon"
  cp "$predictions" "$output/asr_pred.jsonl"
  "$PY" "$L/infer_tts.py" --asr-jsonl "$output/asr_pred.jsonl" \
    --out "$output/cosyvoice_recon" --model "$model" \
    --prompt-wav "$PROMPT" --prompt-text "$PROMPT_TEXT" --expected-rows "$n" \
    > "$output/tts.log" 2>&1
  if [[ ! -s "$output/reconstruction_score.json" ]]; then
    "$PY" "$A/scripts/common/score_reconstruction.py" "$output/cosyvoice_recon" \
      --whisper_model medium --download_root "$A/checkpoints/whisper_medium_base" \
      --device cuda --pad_seconds 0 --seed 0 --expected_rows "$n" \
      --out_json "$output/reconstruction_score.json.tmp" > "$output/score.log" 2>&1
    mv "$output/reconstruction_score.json.tmp" "$output/reconstruction_score.json"
  fi
  "$PY" "$A/LOSO/validate_cosyvoice_run.py" --run_dir "$output" --expected_rows "$n"
}

if [[ "$PHASE" == train ]]; then
  if [[ ! -s "$DATA/PREPARED" ]]; then
    "$PY" "$L/prepare.py" --project "$P" --fold "$FOLD"
  fi
  INIT=$("$PY" "$L/checkpoints.py" latest --base "$BASE" --ckpt "$CKPT")
  {
    echo "[$(date -Is)] training fold=$FOLD checkpoint=$INIT"
    "$PY" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
      "$CV/cosyvoice/bin/train.py" --train_engine torch_ddp \
      --config "$DATA/cosyvoice2_sft.yaml" \
      --train_data "$DATA/train/parquet/data.list" --cv_data "$DATA/dev/parquet/data.list" \
      --qwen_pretrain_path "$BASE/CosyVoice-BlankEN" --onnx_path "$BASE" \
      --model llm --checkpoint "$INIT" --model_dir "$CKPT/llm" \
      --tensorboard_dir "$CKPT/llm/tensorboard" --ddp.dist_backend nccl \
      --num_workers 2 --prefetch 4 --pin_memory --use_amp
  }
elif [[ "$PHASE" == test ]]; then
  [[ -s "$OUT/COMPLETE" ]] && exit 0
  : "${TTS_MODEL:?set TTS_MODEL to an explicit CosyVoice model directory}"
  PRED=$A/results/loso/$FOLD/finetuned/asr_pred.jsonl
  EXPECTED=$(wc -l < "$P/datasets/TORGO/loso/severe/$FOLD/test.jsonl")
  [[ $(wc -l < "$PRED") -eq $EXPECTED ]]
  evaluate "$TTS_MODEL" "$PRED" "$OUT"
  "$PY" "$A/scripts/common/score_asr.py" "$PRED" --output "$OUT/source_asr_score.json" --expected_rows "$EXPECTED"
  CONTROL=$A/results/loso/$FOLD/cosyvoice/asr_finetuned_tts_zero_v2_control
  evaluate "$BASE" "$PRED" "$CONTROL"
  cp "$OUT/source_asr_score.json" "$CONTROL/source_asr_score.json"
  printf 'fold=%s\ncompleted=%s\n' "$FOLD" "$(date -Is)" > "$CONTROL/COMPLETE"
  printf 'fold=%s\ncompleted=%s\n' "$FOLD" "$(date -Is)" > "$OUT/COMPLETE"
else
  echo "unknown phase=$PHASE" >&2
  exit 2
fi
