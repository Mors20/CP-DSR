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
FOLD=${1:?fold required}; GPUS=${2:?comma-separated gpus required}
ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR; M=$ROOT/maskgct_whisper_s2a
F=$P/baselines/flow_matching_dsr_paperfaithful_v2
L=$F/LOSO
PY=$ROOT/conda_envs/seedvc/bin/python
DATA=$L/artifacts/$FOLD
CKPT=$P/checkpoints/torgo/loso/$FOLD/baselines/flow_matching
OUT=$L/results/$FOLD
INIT=$M/baselines/flow_matching_dsr_paperfaithful_v2/stage1_libri_same_audio_16k_fixed/ckpts/model.pt
BIGVGAN=$P/baselines/ez_vc_torgo/assets/bigvgan_16khz
IFS=, read -ra GPU_LIST <<< "$GPUS"; WORLD=${#GPU_LIST[@]}
GRAD=$((96 / (4 * WORLD)))
[[ $((4 * WORLD * GRAD)) -eq 96 ]]
mkdir -p "$CKPT" "$OUT/recon" "$L/logs/$FOLD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_CACHE=$M/hf_cache/transformers

case ${PHASE:?set PHASE=train or eval} in
train)
  "$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$P/protocols/torgo_loso/$FOLD/train.jsonl" "$DATA/train_units.jsonl"
  state=(--init_model "$INIT")
  [[ -s "$CKPT/ckpts/last.pt" ]] && state=(--resume "$CKPT/ckpts/last.pt")
  CUDA_VISIBLE_DEVICES=$GPUS "$PY" -m torch.distributed.run --standalone --nproc_per_node=$WORLD \
    "$F/train_stage1.py" --units "$DATA/train_units.jsonl" --out "$CKPT" \
    --target_key tgt --include_torgo --objective full_generation \
    --max_steps 0 --warmup_steps 10000 --lr 1e-5 \
    --batch_size 4 --grad_accum "$GRAD" --num_workers 8 --max_frames 0 \
    --save_every 2000 --log_every 20 "${state[@]}"
  ;;
eval)
  "$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$P/protocols/torgo_loso/$FOLD/test.jsonl" "$DATA/test_units.jsonl"
  EXPECTED=$(wc -l < "$DATA/test_units.jsonl")
  ;;
*) exit 2 ;;
esac
[[ $PHASE == eval ]] || exit 0

FINAL=${MODEL:-$CKPT/ckpts/last.pt}
pids=()
for shard in "${!GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES=${GPU_LIST[$shard]} "$PY" "$F/eval_stage2_full.py" \
    --ckpt "$FINAL" --units "$DATA/test_units.jsonl" --out "$OUT/recon" \
    --bigvgan "$BIGVGAN" --shard_id "$shard" --num_shards "$WORLD" \
    --steps 32 --cfg_strength 3.0 --expected_rows "$EXPECTED" \
    > "$OUT/eval_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
OUT="$OUT" EXPECTED="$EXPECTED" "$PY" - <<'PY'
import json, os
from pathlib import Path
out=Path(os.environ['OUT']); expected=int(os.environ['EXPECTED']); rows=[]
for path in sorted((out/'recon').glob('metadata_shard*.jsonl')):
    rows.extend(json.loads(line) for line in path.open() if line.strip())
rows.sort(key=lambda row: row['index'])
assert len(rows)==expected and len({row['index'] for row in rows})==expected, (len(rows),expected)
with (out/'recon'/'metadata_step200000.jsonl').open('w') as target:
    for row in rows: target.write(json.dumps(row)+'\n')
PY
CUDA_VISIBLE_DEVICES=${GPU_LIST[0]} "$PY" "$P/baselines/ASR-TTS/scripts/cosyvoice/score_whisper_torgo_robust.py" \
  "$OUT/recon" --whisper_model medium \
  --download_root "$P/baselines/ASR-TTS/checkpoints/whisper_medium_base" \
  --expected_rows "$EXPECTED" --out_json "$OUT/whisper_medium_wer.json"
printf 'fold=%s\ncompleted=%s\n' "$FOLD" "$(date -Is)" > "$OUT/COMPLETE"
