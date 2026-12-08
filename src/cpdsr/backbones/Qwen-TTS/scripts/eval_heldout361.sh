#!/usr/bin/env bash
set -euo pipefail

BASE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(cd "$BASE/../.." && pwd)
AUTODL_TMP=$(cd "$PROJECT/.." && pwd)
PYTHON=${PYTHON:-$AUTODL_TMP/conda_envs/qwen3tts/bin/python}
QWEN_MODEL=${QWEN_MODEL:-$AUTODL_TMP/pretrained_models/Qwen3-TTS-12Hz-0.6B-Base}
CACHE_DIR=${CACHE_DIR:-$BASE/cache}
CHECKPOINT=${CHECKPOINT:-$PROJECT/checkpoints/torgo/utterance_heldout/qwen_tts/stage2/model.pt}
OUTPUT_DIR=${OUTPUT_DIR:-$BASE/results/heldout361}
export CUDA_VISIBLE_DEVICES=${GPU:?Set GPU to an explicitly allocated device}

export PYTHONPATH="$BASE/third_party/qwen3_tts:$BASE/src:${PYTHONPATH:-}"
export HF_HOME=${HF_HOME:-$AUTODL_TMP/hf_cache_qwen3tts}

mkdir -p "$CACHE_DIR" "$OUTPUT_DIR"

"$PYTHON" "$BASE/src/eval_stage2.py" \
  --model "$QWEN_MODEL" \
  --checkpoint "$CHECKPOINT" \
  --ctc-checkpoint "${FRONTEND:-$PROJECT/checkpoints/torgo/utterance_heldout/stage1_text}" \
  --manifest "$BASE/manifests/pairs_val_torgo_path_filt04.jsonl" \
  --prompt-wav "$BASE/assets/59d42fb4013c06d7.wav" \
  --cache-dir "$CACHE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --limit 361 \
  --max-new-tokens 512 \
  > "$OUTPUT_DIR/eval.log" 2>&1

"$PYTHON" "$BASE/src/score_whisper_torgo.py" "$OUTPUT_DIR" \
  --whisper-model medium \
  --download-root "$AUTODL_TMP/hf_cache/xdg/whisper" \
  --device cuda \
  --output-json "$OUTPUT_DIR/whisper_medium.json" \
  > "$OUTPUT_DIR/score.log" 2>&1

touch "$OUTPUT_DIR/COMPLETE"
