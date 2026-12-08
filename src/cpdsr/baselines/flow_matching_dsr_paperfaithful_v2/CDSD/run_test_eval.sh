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
P=$BASE/CP-DSR; F=$P/baselines/flow_matching_dsr_paperfaithful_v2; C=$F/CDSD
EXP=$P/experiments/CDSD_CosyVoice; PY=$BASE/conda_envs/seedvc/bin/python
TEST=$P/protocols/cdsd/test.jsonl
UNITS=$C/units_test; OUT=$C/results/test8701_step100000
BIGVGAN=$P/baselines/ez_vc_torgo/assets/bigvgan_16khz
mkdir -p "$UNITS" "$OUT/recon" "$OUT/logs"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE=$BASE/maskgct_whisper_s2a/hf_cache/transformers
cp -n "$C/units/wavlm_large_l21_k512.joblib" "$UNITS/"
if [[ ! -s "$UNITS/valid_units.jsonl" ]]; then
  CUDA_VISIBLE_DEVICES=6 "$PY" "$F/extract_wavlm_l21_units.py" \
    --train_manifest "$TEST" --val_manifest "$TEST" --out_dir "$UNITS" \
    --model_id microsoft/wavlm-large --layer 21 --k 512 --device cuda:0 --no_vad \
    --convert_only --split valid --inference_batch_size 4 --load_workers 8 \
    > "$OUT/logs/extract_test_units.log" 2>&1
fi
test "$(wc -l < "$UNITS/valid_units.jsonl")" -eq 8701
"$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$TEST" "$UNITS/valid_units.jsonl"
gpus=(6 7); pids=()
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES=${gpus[$shard]} "$PY" "$F/eval_stage2_full.py" \
    --ckpt "$C/checkpoints/ckpts/model.pt" --units "$UNITS/valid_units.jsonl" \
    --out "$OUT/recon" --bigvgan "$BIGVGAN" --shard_id "$shard" --num_shards 2 \
    --steps 32 --cfg_strength 1.0 --expected_rows 8701 > "$OUT/logs/gen_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$PY" - "$OUT/recon" <<'PY'
import json, os, pathlib, sys
d=pathlib.Path(sys.argv[1]); rows=[]
for p in sorted(d.glob("metadata_shard*.jsonl")): rows += [json.loads(x) for x in p.open() if x.strip()]
rows.sort(key=lambda x:x["index"])
assert len(rows)==8701 and len({x["index"] for x in rows})==8701,len(rows)
with (d/"metadata_for_wenet.jsonl").open("w",encoding="utf-8") as f:
    for x in rows:
        wav=d/(x["tag"]+"_full.wav"); assert wav.is_file(),wav
        f.write(json.dumps({"wav":str(wav),"ref":x["ref"],"speaker":x.get("group"),"utt_id":x["index"]},ensure_ascii=False)+"\n")
PY
export PYTHONPATH="$EXP/wenet_env/lib/python3.10/site-packages:${PYTHONPATH:-}"
"${CPDSR_RUNTIME}/conda_envs/wenet/bin/python" "$EXP/score_wenet_cer.py" --metadata "$OUT/recon/metadata_for_wenet.jsonl" \
  --out "$OUT/cer_wenet_test.json" --experiment_root "$EXP" --batch 16 > "$OUT/cer_wenet_test.txt" 2>&1
touch "$OUT/EVAL_COMPLETE"
