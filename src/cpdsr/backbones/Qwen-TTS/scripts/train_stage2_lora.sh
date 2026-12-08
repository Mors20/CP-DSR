#!/usr/bin/env bash
set -euo pipefail

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(cd "$BASE/../.." && pwd)
AUTODL_TMP=$(cd "$PROJECT/.." && pwd)
PYTHON=${PYTHON:-$AUTODL_TMP/conda_envs/qwen3tts/bin/python}
QWEN_MODEL=${QWEN_MODEL:-$AUTODL_TMP/pretrained_models/Qwen3-TTS-12Hz-0.6B-Base}
CACHE_DIR=${CACHE_DIR:-$BASE/cache}
OUTPUT_DIR=${OUTPUT_DIR:-$BASE/runs/stage2_lora_r2_xvec}
export CUDA_VISIBLE_DEVICES=${GPU:?Set GPU to an explicitly allocated device}
STEPS=${STEPS:-0}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-16}
WARMUP_STEPS=${WARMUP_STEPS:-1000}
SAVE_EVERY=${SAVE_EVERY:-250}
MILESTONE_EVERY=${MILESTONE_EVERY:-1000}
LOG_EVERY=${LOG_EVERY:-10}
VAL_EVERY=${VAL_EVERY:-500}
VAL_SAMPLES=${VAL_SAMPLES:-8}

export PYTHONPATH="$BASE/third_party/qwen3_tts:$BASE/src:${PYTHONPATH:-}"
export HF_HOME=${HF_HOME:-$AUTODL_TMP/hf_cache_qwen3tts}

resume_args=()
if [[ -n "${RESUME:-}" ]]; then
  resume_args=(--resume "$RESUME")
fi

mkdir -p "$CACHE_DIR" "$OUTPUT_DIR"

"$PYTHON" "$BASE/src/train_stage2.py" \
  --model "$QWEN_MODEL" \
  --ctc-checkpoint "${FRONTEND:-$PROJECT/checkpoints/torgo/utterance_heldout/stage1_text}" \
  --train-manifest "$BASE/manifests/pairs_train_os_filt04.jsonl" \
  --val-manifest "$BASE/manifests/pairs_val_filt04.jsonl" \
  --prompt-wav "$BASE/assets/59d42fb4013c06d7.wav" \
  --cache-dir "$CACHE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --learning-rate 2e-4 \
  --lora-r 2 \
  --lora-alpha 8 \
  --lora-dropout 0 \
  --x-vector-only \
  --audio-learning-rate 2e-4 \
  --gen-ctc-learning-rate 1e-3 \
  --gen-ctc-weight 0.3 \
  --gen-ctc-ramp-steps 1000 \
  --warmup-steps "$WARMUP_STEPS" \
  --save-every "$SAVE_EVERY" \
  --milestone-every "$MILESTONE_EVERY" \
  --log-every "$LOG_EVERY" \
  --val-every "$VAL_EVERY" \
  --val-samples "$VAL_SAMPLES" \
  "${resume_args[@]}"
