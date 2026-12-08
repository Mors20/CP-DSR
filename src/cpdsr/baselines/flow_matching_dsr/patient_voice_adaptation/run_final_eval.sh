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

AUTODL=${CPDSR_RUNTIME}
ROOT=$AUTODL/CP-DSR
BASE=$ROOT/baselines/flow_matching_dsr
HERE=$BASE/patient_voice_adaptation
PY=$AUTODL/conda_envs/seedvc/bin/python
CKPT=${CKPT:-$ROOT/checkpoints/torgo/utterance_heldout/flow_matching/patient_voice.pt}
UNITS=${UNITS:-$CPDSR_RUNTIME/CP-DSR/protocol_features/torgo_utterance/valid_units.jsonl}
BIGVGAN=${BIGVGAN:-$ROOT/baselines/ez_vc_torgo/assets/bigvgan_16khz}
: "${OUT:?Set OUT to a new output directory}"
: "${GPU_IDS:?Set GPU_IDS to a comma-separated list of available GPUs}"
IFS=, read -r -a GPUS <<< "$GPU_IDS"
test "${#GPUS[@]}" -gt 0
test -f "$CKPT"
test -f "$UNITS"
"$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$ROOT/protocols/torgo_utterance/test.jsonl" "$UNITS"
if [[ -e "$OUT" ]]; then echo "Refusing to overwrite $OUT" >&2; exit 2; fi
export HF_HOME=$AUTODL/hf_cache
export TRANSFORMERS_CACHE=$AUTODL/hf_cache/hub

mkdir -p "$OUT"
for shard in "${!GPUS[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPUS[$shard]} "$PY" "$BASE/eval_stage2_full.py" \
    --ckpt "$CKPT" --units "$UNITS" --out "$OUT" --bigvgan "$BIGVGAN" \
    --shard_id "$shard" --num_shards "${#GPUS[@]}" --steps 32 --cfg_strength 3.0 \
    --duration_key src --expected_rows 361 \
    >"$OUT/generate_shard${shard}.log" 2>&1 &
  pids[$shard]=$!
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" == 0 ]] || exit 1

"$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = []
for path in sorted(out.glob("metadata_shard*.jsonl")):
    rows.extend(json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
rows.sort(key=lambda row: row["index"])
assert len(rows) == 361, len(rows)
assert len({row["index"] for row in rows}) == 361
with (out / "metadata.jsonl").open("w", encoding="utf-8") as stream:
    for row in rows:
        row["wav"] = str(out / f"{row['tag']}_full.wav")
        row["text"] = row["ref"]
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
touch "$OUT/GENERATION_COMPLETE"
