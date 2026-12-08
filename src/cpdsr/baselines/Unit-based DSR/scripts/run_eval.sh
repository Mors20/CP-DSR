#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TOKAN="$ROOT/third_party/TokAN"
RUNTIME=$(cd "$ROOT/../../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-$RUNTIME/conda_envs/unit_based/bin/python}
: "${EVAL_GPUS:?Set EVAL_GPUS to available GPUs (comma-separated)}"
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/results/reproduction_heldout361}
LM_CHECKPOINT=${LM_CHECKPOINT:-$ROOT/../../checkpoints/torgo/utterance_heldout/unit_based/final_model.pt}
MANIFEST=${MANIFEST:-$ROOT/manifests/pairs_val_torgo_path_filt04.jsonl}
SSL_MODEL=${SSL_MODEL:-$RUNTIME/models/wavlm-large}
test -f "$LM_CHECKPOINT"
test -f "$SSL_MODEL/config.json"
mkdir -p "$OUTPUT_DIR/wavs"

export PYTHONPATH="$TOKAN${PYTHONPATH:+:$PYTHONPATH}"
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$ROOT/assets/hf_cache/transformers}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
IFS=, read -ra GPUS <<< "$EVAL_GPUS"
SHARDS=${#GPUS[@]}

pids=()
for shard in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPUS[$shard]}" "$PYTHON_BIN" "$ROOT/scripts/eval_batch.py" \
    --manifest "$MANIFEST" --output-dir "$OUTPUT_DIR/wavs" \
    --metadata "$OUTPUT_DIR/metadata.shard${shard}.jsonl" \
    --reference-wav "$ROOT/assets/fixed_train_piper_reference.wav" \
    --config "$TOKAN/checkpoints/default/tokan.model-only.yaml" \
    --lm-checkpoint "$LM_CHECKPOINT" \
    --quantizer-checkpoint "$TOKAN/checkpoints/default/quantizer.pt" \
    --hift-checkpoint "$TOKAN/checkpoints/default/hift.pt" \
    --ssl-model "$SSL_MODEL" \
    --shard-id "$shard" --num-shards "$SHARDS" \
    --beam-size 10 --n-timesteps 32 --max-token-ratio 5.0 \
    >"$OUTPUT_DIR/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" == 0 ]] || exit 1

"$PYTHON_BIN" "$ROOT/scripts/prepare_score_input.py" --eval-dir "$OUTPUT_DIR"
CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON_BIN" "$ROOT/scripts/score_whisper_torgo.py" \
  "$OUTPUT_DIR/score_input" --whisper_model medium --download_root "$ROOT/assets/whisper" \
  --out_json "$OUTPUT_DIR/whisper_medium_wer.json"
