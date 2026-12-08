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
F=$P/baselines/flow_matching_dsr_paperfaithful_v2; L=$F/LOSO
PY=$ROOT/conda_envs/seedvc/bin/python
MANIFEST="$P/baselines/Unit-based DSR/LOSO/artifacts/supplement_manifest.jsonl"
OUT=$L/artifacts/supplement_units
KMEANS=$M/baselines/flow_matching_dsr_paperfaithful_v2/units_wavlm_l21_k512_libri_no_vad_16k_fixed/wavlm_large_l21_k512.joblib
mkdir -p "$OUT" "$L/logs/supplement_units"
cp -f "$KMEANS" "$OUT/wavlm_large_l21_k512.joblib"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE=$M/hf_cache/transformers
pids=()
for shard in 0 1; do
  gpu=$((6 + shard))
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$F/extract_wavlm_l21_units.py" \
    --train_manifest "$MANIFEST" --val_manifest "$MANIFEST" --out_dir "$OUT" \
    --layer 21 --k 512 --no_vad --convert_only --split train \
    --inference_batch_size 8 --load_workers 4 --num_shards 2 --shard_id "$shard" \
    --out_suffix ".shard$(printf '%02d' "$shard")" \
    > "$L/logs/supplement_units/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
EXPECTED=$(wc -l < "$MANIFEST")
OUT="$OUT" EXPECTED="$EXPECTED" "$PY" - <<'PY'
import json, os
from pathlib import Path
root=Path(os.environ['OUT']); expected=int(os.environ['EXPECTED']); rows=[]
for path in sorted(root.glob('train_units.shard*.jsonl')):
    rows.extend(json.loads(line) for line in path.open() if line.strip())
rows.sort(key=lambda row: row['_pf_idx'])
assert len(rows)==expected and not any(row.get('error') or not row.get('src_units') for row in rows), (len(rows),expected)
with (root/'train_units.jsonl').open('w') as target:
    for row in rows: target.write(json.dumps(row)+'\n')
PY
touch "$OUT/COMPLETE"
