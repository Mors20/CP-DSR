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
P=$BASE/CP-DSR; A=$P/baselines/ASR-TTS/CDSD
PY=$BASE/conda_envs/seedvc/bin/python
MODEL=$P/assets/piper/zh_CN-chaowen-medium/zh_CN-chaowen-medium.onnx
EXP=$P/experiments/CDSD_CosyVoice
SHARDS=${SHARDS:-16}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$BASE/hf_cache TRANSFORMERS_CACHE=$BASE/hf_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

pids=()
for mode in zero_shot finetuned; do
  mkdir -p "$A/$mode/recon/shards" "$A/$mode/recon/logs"
  for ((s=0;s<SHARDS;s++)); do
    "$PY" "$A/scripts/run_piper_tts_cdsd.py" --asr "$A/$mode/asr.jsonl" \
      --out "$A/$mode/recon" --model "$MODEL" --shard-id "$s" --num-shards "$SHARDS" \
      --metadata "$A/$mode/recon/shards/metadata.shard${s}.jsonl" \
      > "$A/$mode/recon/logs/shard${s}.log" 2>&1 &
    pids+=("$!")
  done
done
for pid in "${pids[@]}"; do wait "$pid"; done

for mode in zero_shot finetuned; do
  "$PY" - "$A/$mode/recon" "$SHARDS" <<'PY'
import json, os, sys
root=sys.argv[1]; shards=int(sys.argv[2]); rows=[]
for s in range(shards):
    p=os.path.join(root,"shards",f"metadata.shard{s}.jsonl")
    rows += [json.loads(x) for x in open(p,encoding="utf-8") if x.strip()]
rows.sort(key=lambda x:x["tag"])
assert len(rows)==8691 and len({x["tag"] for x in rows})==8691,len(rows)
missing=[x for x in rows if not os.path.isfile(x["full_wav"])]
assert not missing,len(missing)
with open(os.path.join(root,"metadata.jsonl"),"w",encoding="utf-8") as f:
    for x in rows:f.write(json.dumps(x,ensure_ascii=False)+"\n")
PY
done

export PYTHONPATH="$EXP/wenet_env/lib/python3.10/site-packages:${PYTHONPATH:-}"
for mode in zero_shot finetuned; do
  "${CPDSR_RUNTIME}/conda_envs/wenet/bin/python" "$EXP/score_wenet_cer.py" \
    --metadata "$A/$mode/recon/metadata.jsonl" --out "$A/$mode/cer_wenet_test.json" \
    --experiment_root "$EXP" --batch 16 > "$A/$mode/cer_wenet_test.txt" 2>&1
  touch "$A/$mode/EVAL_COMPLETE"
done
touch "$A/ASRTTS_EVAL_COMPLETE"
