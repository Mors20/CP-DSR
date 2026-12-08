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
ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR; M=$ROOT/maskgct_whisper_s2a
F=$P/baselines/flow_matching_dsr_paperfaithful_v2
L=$F/LOSO; PY=$ROOT/conda_envs/seedvc/bin/python
DATA=$L/artifacts
KMEANS=$M/baselines/flow_matching_dsr_paperfaithful_v2/units_wavlm_l21_k512_libri_no_vad_16k_fixed/wavlm_large_l21_k512.joblib
mkdir -p "$DATA/test_extract" "$L/logs/test_extract"
cp -f "$KMEANS" "$DATA/test_extract/wavlm_large_l21_k512.joblib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE=$M/hf_cache/transformers
pids=()
for shard in 0 1; do
  gpu=$((6 + shard))
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$F/extract_wavlm_l21_units.py" \
    --train_manifest "$DATA/all_tests.jsonl" --val_manifest "$DATA/all_tests.jsonl" \
    --out_dir "$DATA/test_extract" --layer 21 --k 512 --no_vad --convert_only \
    --split train --inference_batch_size 8 --load_workers 4 \
    --num_shards 2 --shard_id "$shard" --out_suffix ".shard$(printf '%02d' "$shard")" \
    > "$L/logs/test_extract/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$PY" "$L/split_test_units.py" \
  --inputs "$DATA/test_extract/train_units.shard00.jsonl" "$DATA/test_extract/train_units.shard01.jsonl" \
  --output-root "$DATA"
touch "$DATA/TEST_UNITS_COMPLETE"
