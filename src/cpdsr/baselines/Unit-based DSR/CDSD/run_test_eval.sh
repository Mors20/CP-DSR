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
P=$BASE/CP-DSR; U="$P/baselines/Unit-based DSR"; C=$U/CDSD
EXP=$P/experiments/CDSD_CosyVoice
PY=$U/environment/venv/bin/python
MANIFEST=$P/protocols/cdsd/test.jsonl
OUT=$C/results/test8701_final
REF=$("$BASE/conda_envs/seedvc/bin/python" -c "import json; print(json.loads(open('$P/protocols/cdsd/train.jsonl').readline())['tgt'])")
mkdir -p "$OUT/wavs"
export PYTHONPATH="$U/third_party/TokAN"
export TRANSFORMERS_CACHE=$BASE/maskgct_whisper_s2a/hf_cache/transformers
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
gpus=(0 1 2); pids=()
for shard in 0 1 2; do
  CUDA_VISIBLE_DEVICES=${gpus[$shard]} "$PY" "$U/scripts/eval_batch.py" \
    --manifest "$MANIFEST" --output-dir "$OUT/wavs" --metadata "$OUT/metadata.shard${shard}.jsonl" \
    --reference-wav "$REF" --config "$U/third_party/TokAN/checkpoints/default/tokan.model-only.yaml" \
    --lm-checkpoint "$P/checkpoints/cdsd/unit_based/final_model.pt" \
    --quantizer-checkpoint "$U/third_party/TokAN/checkpoints/default/quantizer.pt" \
    --hift-checkpoint "$U/third_party/TokAN/checkpoints/default/hift.pt" \
    --shard-id "$shard" --num-shards 3 --beam-size 10 --n-timesteps 32 --max-token-ratio 5.0 \
    > "$OUT/shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$BASE/conda_envs/seedvc/bin/python" - "$OUT" <<'PY'
import json, os, sys
root=sys.argv[1]; rows=[]
for i in range(3):
    rows += [json.loads(x) for x in open(os.path.join(root,f"metadata.shard{i}.jsonl"),encoding="utf-8") if x.strip()]
rows.sort(key=lambda x:x["index"])
assert len(rows)==8701 and len({x["index"] for x in rows})==8701,len(rows)
assert not [x for x in rows if x.get("error")],sum(bool(x.get("error")) for x in rows)
with open(os.path.join(root,"metadata_for_wenet.jsonl"),"w",encoding="utf-8") as f:
    for x in rows:
        f.write(json.dumps({"wav":x["wav"],"ref":x["text_norm"],"speaker":x["group"],"utt_id":x["index"]},ensure_ascii=False)+"\n")
PY
export PYTHONPATH="$EXP/wenet_env/lib/python3.10/site-packages:${PYTHONPATH:-}"
"${CPDSR_RUNTIME}/conda_envs/wenet/bin/python" "$EXP/score_wenet_cer.py" --metadata "$OUT/metadata_for_wenet.jsonl" \
  --out "$OUT/cer_wenet_test.json" --experiment_root "$EXP" --batch 16 > "$OUT/cer_wenet_test.txt" 2>&1
touch "$OUT/EVAL_COMPLETE"
