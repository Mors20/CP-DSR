#!/usr/bin/env bash
set -euo pipefail
FOLD="${1:?usage: run_stage1.sh F01 [smoke]}"
MODE="${2:-train}"
REL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_BASE="${DATA_BASE:-$(cd "$REL/../../.." && pwd)}"
PYBIN="${PYBIN:-$DATA_BASE/conda_envs/seedvc/bin/python}"
MAN="$REL/../../datasets/TORGO/loso/severe/$FOLD"
OUT="$REL/../../checkpoints/torgo/loso/$FOLD/stage1_text"
[[ "$MODE" == smoke ]] && OUT="$REL/results/loso_smoke/$FOLD/stage1_text"
mkdir -p "$OUT" "$REL/results/loso_logs/$FOLD"
EXTRA=()
[[ "$MODE" == smoke ]] && EXTRA+=(--smoke)
[[ "$MODE" != smoke ]] && EXTRA+=(--resume)
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$PYBIN" "$REL/datasets/TORGO_LOSO/train_stage1_wavlm_ctc.py" \
  --fold "$FOLD" --test_speaker "$FOLD" --out "$OUT" \
  --train_manifest "$MAN/train_stage1.jsonl" --val_manifest "$MAN/dev.jsonl" \
  --max_steps 0 --eval_steps 1000 "${EXTRA[@]}"
