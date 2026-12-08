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
P=$ROOT/CP-DSR; U="$P/baselines/Unit-based DSR"; L=$U/LOSO
PY=$U/environment/venv/bin/python; TOKAN=$U/third_party/TokAN
PRETRAIN=$TOKAN/checkpoints/default
MANIFEST=$L/artifacts/supplement_manifest.jsonl
RAW=$L/artifacts/supplement_raw; PHONE=$L/artifacts/supplement_phone
mkdir -p "$RAW" "$PHONE" "$L/logs/extra_cache"
EXPECTED=$(wc -l < "$MANIFEST")
export PYTHONPATH=$TOKAN TRANSFORMERS_CACHE=$U/assets/hf_cache/transformers
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
pids=()
for spec in 0:0 1:1 2:3 3:4; do
  shard=${spec%%:*}; gpu=${spec##*:}
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$U/scripts/extract_token_pairs.py" \
    --manifest "$MANIFEST" --output "$RAW/supplement.shard${shard}.jsonl" \
    --config "$PRETRAIN/tokan.model-only.yaml" --checkpoint "$PRETRAIN/quantizer.pt" \
    --shard-id "$shard" --num-shards 4 --batch-size 8 --collapse --device cuda \
    > "$L/logs/extra_cache/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$PY" "$U/scripts/prepare_phone_cache.py" \
  --inputs "$RAW"/supplement.shard*.jsonl --output-dir "$PHONE" --expected "$EXPECTED"
[[ $(wc -l < "$PHONE/train_torgo.jsonl") -eq "$EXPECTED" ]]
[[ $(wc -l < "$PHONE/train_libri.jsonl") -eq 0 ]]
touch "$PHONE/COMPLETE"
