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

BASE=${CPDSR_RUNTIME}
P=$BASE/CP-DSR
B=$P/baselines/ASR-TTS/CDSD
OUT=$B/test8701
PY=$BASE/conda_envs/seedvc/bin/python
MANIFEST=$P/protocols/cdsd/test.jsonl
WHISPER=$P/baselines/ASR-TTS/checkpoints/whisper_medium_base
ADAPTER=$B/checkpoints/whisper_medium_cdsd_lora/last
PIPER=$P/assets/piper/zh_CN-chaowen-medium/zh_CN-chaowen-medium.onnx
EXP=$P/experiments/CDSD_CosyVoice
SHARDS=${SHARDS:-16}

test "$(wc -l < "$MANIFEST")" -eq 8701
mkdir -p "$OUT" "$OUT/logs"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$BASE/hf_cache TRANSFORMERS_CACHE=$BASE/hf_cache

"$PY" - "$MANIFEST" "$OUT" <<'PY'
import json, os, sys
manifest, root = sys.argv[1:]
streams = [open(os.path.join(root, f"test_shard{i}.jsonl"), "w", encoding="utf-8") for i in range(2)]
try:
    for index, line in enumerate(open(manifest, encoding="utf-8")):
        row = json.loads(line)
        row["tag"] = f"cdsd_test_{index:06d}"
        streams[index % 2].write(json.dumps(row, ensure_ascii=False) + "\n")
finally:
    for stream in streams: stream.close()
PY

run_asr_shard() {
  local mode=$1 shard=$2 gpu=$3 adapter=${4:-}
  mkdir -p "$OUT/$mode/shards"
  local args=(--manifest "$OUT/test_shard${shard}.jsonl" --out "$OUT/$mode/shards/asr_${shard}.jsonl" --cache "$WHISPER")
  if [[ -n "$adapter" ]]; then args+=(--adapter "$adapter"); fi
  CUDA_VISIBLE_DEVICES=$gpu "$PY" "$B/scripts/run_whisper_asr_cdsd.py" "${args[@]}" \
    >"$OUT/logs/asr_${mode}_${shard}.log" 2>&1
}

run_asr_shard zero_shot 0 3 & p0=$!
run_asr_shard zero_shot 1 6 & p1=$!
run_asr_shard finetuned 0 4 "$ADAPTER" & p2=$!
run_asr_shard finetuned 1 7 "$ADAPTER" & p3=$!
wait "$p0"; wait "$p1"; wait "$p2"; wait "$p3"

for mode in zero_shot finetuned; do
  "$PY" - "$OUT/$mode" <<'PY'
import json, os, sys
root = sys.argv[1]
rows = []
for shard in range(2):
    rows.extend(json.loads(line) for line in open(os.path.join(root, "shards", f"asr_{shard}.jsonl"), encoding="utf-8") if line.strip())
rows.sort(key=lambda row: row["tag"])
assert len(rows) == 8701, len(rows)
assert len({row["tag"] for row in rows}) == 8701
with open(os.path.join(root, "asr.jsonl"), "w", encoding="utf-8") as stream:
    for row in rows: stream.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
  touch "$OUT/$mode/ASR_COMPLETE"
done

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pids=()
for mode in zero_shot finetuned; do
  mkdir -p "$OUT/$mode/recon/shards" "$OUT/$mode/recon/logs"
  for ((s=0;s<SHARDS;s++)); do
    "$PY" "$B/scripts/run_piper_tts_cdsd.py" \
      --asr "$OUT/$mode/asr.jsonl" --out "$OUT/$mode/recon" --model "$PIPER" \
      --shard-id "$s" --num-shards "$SHARDS" \
      --metadata "$OUT/$mode/recon/shards/metadata.shard${s}.jsonl" \
      >"$OUT/$mode/recon/logs/shard${s}.log" 2>&1 &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done

for mode in zero_shot finetuned; do
  "$PY" - "$OUT/$mode/recon" "$SHARDS" <<'PY'
import json, os, sys
root, shards = sys.argv[1], int(sys.argv[2])
rows = []
for shard in range(shards):
    path = os.path.join(root, "shards", f"metadata.shard{shard}.jsonl")
    rows.extend(json.loads(line) for line in open(path, encoding="utf-8") if line.strip())
rows.sort(key=lambda row: row["tag"])
assert len(rows) == 8701, len(rows)
assert len({row["tag"] for row in rows}) == 8701
assert not [row for row in rows if not os.path.isfile(row["full_wav"])]
with open(os.path.join(root, "metadata.jsonl"), "w", encoding="utf-8") as stream:
    for row in rows:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
PY
  touch "$OUT/$mode/TTS_COMPLETE"
done

score() {
  local mode=$1 gpu=$2
  CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH="$EXP/wenet_env/lib/python3.10/site-packages:${PYTHONPATH:-}" \
    "${CPDSR_RUNTIME}/conda_envs/wenet/bin/python" "$EXP/score_wenet_cer.py" \
      --metadata "$OUT/$mode/recon/metadata.jsonl" \
      --out "$OUT/$mode/cer_wenet_test8701.json" --experiment_root "$EXP" --batch 16 \
      >"$OUT/logs/wenet_${mode}.log" 2>&1
  touch "$OUT/$mode/WENET_COMPLETE"
}

score zero_shot 3 & p0=$!
score finetuned 4 & p1=$!
wait "$p0"; wait "$p1"
touch "$OUT/COMPLETE"
