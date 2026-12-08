#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BASELINE_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
GPU=${1:-0}
OUT=${2:-$BASELINE_ROOT/checkpoints/training/whisper_medium_torgo_only_lora}
PYTHON=${PYTHON:-python}
MANIFEST=${MANIFEST:-$BASELINE_ROOT/manifests/pairs_train_torgo_only.jsonl}
WHISPER_CACHE=${WHISPER_CACHE:-$BASELINE_ROOT/checkpoints/whisper_medium_base}

[[ -s "$MANIFEST" ]] || { echo "missing train manifest: $MANIFEST" >&2; exit 3; }
[[ -s "$WHISPER_CACHE/medium.pt" ]] || { echo "missing Whisper base checkpoint" >&2; exit 3; }
mkdir -p "$OUT"
mkdir -p "$BASELINE_ROOT/cache/huggingface" "$BASELINE_ROOT/cache/xdg" "$BASELINE_ROOT/cache/tmp"
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
export HF_HOME="$BASELINE_ROOT/cache/huggingface"
export XDG_CACHE_HOME="$BASELINE_ROOT/cache/xdg"
export TMPDIR="$BASELINE_ROOT/cache/tmp"

exec "$PYTHON" "$BASELINE_ROOT/scripts/common/train_whisper_lora.py" \
  --train_manifest "$MANIFEST" --output_dir "$OUT" \
  --download_root "$WHISPER_CACHE" --updates 0 --batch_size 4 \
  --grad_accum 4 --learning_rate 1e-4 --warmup_updates 100 \
  --save_every 250 --recovery_every 50 --seed 20260801
