#!/usr/bin/env bash
set -euo pipefail

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(cd "$BASE/../.." && pwd)
AUTODL_TMP=$(cd "$PROJECT/.." && pwd)
PYTHON=${PYTHON:-$AUTODL_TMP/conda_envs/qwen3tts/bin/python}
QWEN_MODEL=${QWEN_MODEL:-$AUTODL_TMP/pretrained_models/Qwen3-TTS-12Hz-0.6B-Base}
OUTPUT_DIR=${OUTPUT_DIR:-$BASE/runs/stage3_grpo_cb0_whisper_small_g4_torgo}
CACHE_DIR=${CACHE_DIR:-$BASE/cache/stage3_torgo}
GPU_IDS=${GPU_IDS:-3,4,5}
NPROC=${NPROC:-3}
STEPS=${STEPS:-0}
GROUP_SIZE=${GROUP_SIZE:-4}
UTTS_PER_STEP=${UTTS_PER_STEP:-4}
SAVE_EVERY=${SAVE_EVERY:-250}
EVAL_EVERY=${EVAL_EVERY:-0}
EVAL_SAMPLES=${EVAL_SAMPLES:-12}

export PYTHONPATH="$BASE/third_party/qwen3_tts:$BASE/src:${PYTHONPATH:-}"
export HF_HOME=${HF_HOME:-$AUTODL_TMP/hf_cache_qwen3tts}
export CUDA_VISIBLE_DEVICES=$GPU_IDS
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

mkdir -p "$OUTPUT_DIR" "$CACHE_DIR" "$BASE/logs"

exec "$PYTHON" -m torch.distributed.run \
  --standalone --nproc_per_node="$NPROC" \
  "$BASE/src/train_stage3_grpo.py" \
  --model "$QWEN_MODEL" \
  --stage2-checkpoint "${STAGE2:-$PROJECT/checkpoints/torgo/utterance_heldout/qwen_tts/stage2/model.pt}" \
  --ctc-checkpoint "${FRONTEND:-$PROJECT/checkpoints/torgo/utterance_heldout/stage1_text}" \
  --train-manifest "$BASE/manifests/pairs_train_torgo_only.jsonl" \
  --eval-manifest "$PROJECT/protocols/torgo_utterance/dev.jsonl" \
  --prompt-wav "$BASE/assets/59d42fb4013c06d7.wav" \
  --cache-dir "$CACHE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --whisper-model small \
  --whisper-root "$AUTODL_TMP/hf_cache/xdg/whisper" \
  --group-size "$GROUP_SIZE" \
  --utts-per-step "$UTTS_PER_STEP" \
  --steps "$STEPS" \
  --learning-rate 1e-6 \
  --temperature 0.8 \
  --top-k 25 \
  --top-p 0.95 \
  --max-new-tokens 200 \
  --max-ref-words 4 \
  --save-every "$SAVE_EVERY" \
  --log-every 5 \
  --eval-every "$EVAL_EVERY" \
  --eval-samples "$EVAL_SAMPLES"
