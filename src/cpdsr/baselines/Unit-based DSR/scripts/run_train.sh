#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TOKAN="$ROOT/third_party/TokAN"
PYTHON_BIN=${PYTHON_BIN:-$ROOT/environment/venv/bin/python}
OUTPUT_DIR=${OUTPUT_DIR:-$ROOT/checkpoints/reproduction}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,3,7}
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="$TOKAN"
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$ROOT/assets/hf_cache/transformers}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}

PKG=$(cd "$ROOT/../.." && pwd)
RELEASE=$(cd "$PKG/../.." && pwd)
"$PYTHON_BIN" "$RELEASE/scripts/verify_feature_membership.py" "$PKG/protocols/torgo_utterance/train.jsonl" "$ROOT/artifacts/token_cache_collapsed_phone/train_torgo.jsonl" "$ROOT/artifacts/token_cache_collapsed_phone/train_libri.jsonl"
IFS=, read -ra GPU_LIST <<< "$CUDA_VISIBLE_DEVICES"
"$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="${#GPU_LIST[@]}" \
  "$ROOT/scripts/train_arlm_collapsed_ctc.py" \
  --config "$TOKAN/checkpoints/default/tokan.model-only.yaml" \
  --checkpoint "$TOKAN/checkpoints/default/arlm.pt" \
  --torgo-cache "$ROOT/artifacts/token_cache_collapsed_phone/train_torgo.jsonl" \
  --libri-cache "$ROOT/artifacts/token_cache_collapsed_phone/train_libri.jsonl" \
  --output-dir "$OUTPUT_DIR" \
  --phone-vocab-size 41 \
  --epochs 0 --batch-size 1 --grad-accum 8 --num-workers 4 \
  --lr 5e-5 --warmup-steps 200 \
  --ctc-start 0.1 --ctc-end 0.5 --ctc-ramp-steps 500 \
  --save-steps 500 --log-steps 10 \
  "$@"
