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
R=$ROOT/CP-DSR
M=$ROOT/maskgct_whisper_s2a
CODE=$R/baselines/flow_matching_dsr_paperfaithful_v2
OLD=$M/baselines/flow_matching_dsr_paperfaithful/units_wavlm_large_l21_k512_silero
EXP=$M/baselines/flow_matching_dsr_paperfaithful_v2
UNITS=$EXP/units_wavlm_l21_k512_libri_no_vad_16k_fixed
TRAIN=$EXP/stage1_libri_same_audio_16k_fixed
PY=$ROOT/conda_envs/seedvc/bin/python
mkdir -p "$EXP"
exec 9>"$EXP/.stage1_pipeline.lock"
if ! flock -n 9; then
  echo "another stage1 pipeline instance already holds the lock" >&2
  exit 75
fi
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_CACHE=$M/hf_cache/transformers
mkdir -p "$UNITS" "$EXP/logs" "$TRAIN"
cp -n "$OLD/wavlm_large_l21_k512.joblib" "$UNITS/"
SOURCE_MANIFEST=$R/protocols/torgo_utterance/train.jsonl
MANIFEST=$EXP/stage1_libri_train.jsonl
if [ ! -s "$MANIFEST" ]; then
  "$PY" - "$SOURCE_MANIFEST" "$MANIFEST" <<'PY'
import json, sys
src, dst = sys.argv[1:]
n = 0
with open(src) as fi, open(dst, 'w') as fo:
    for line in fi:
        r = json.loads(line)
        if '/TORGO/' not in r['src']:
            for key in ('src', 'tgt'):
                if isinstance(r.get(key), str):
                    r[key] = r[key].replace('${CPDSR_RUNTIME}/', '${CPDSR_RUNTIME}/')
            fo.write(json.dumps(r) + '\n'); n += 1
assert n > 100000, n
print('libri rows', n)
PY
fi

if [ ! -s "$UNITS/train_units.jsonl" ]; then
  extract_gpus=(4 5)
  num_shards=${#extract_gpus[@]}
  for shard in "${!extract_gpus[@]}"; do
    CUDA_VISIBLE_DEVICES=${extract_gpus[$shard]} "$PY" "$CODE/extract_wavlm_l21_units.py" \
      --train_manifest "$MANIFEST" --val_manifest "$MANIFEST" --out_dir "$UNITS" \
      --layer 21 --k 512 --no_vad --convert_only --split train \
      --inference_batch_size 8 --load_workers 4 \
      --num_shards "$num_shards" --shard_id "$shard" --out_suffix ".shard$(printf '%02d' "$shard")" \
      >"$EXP/logs/units_shard${shard}.log" 2>&1 &
  done
  wait
  "$PY" - "$UNITS" <<'PY'
import json, pathlib, sys
d=pathlib.Path(sys.argv[1]); allrows=[]
for p in sorted(d.glob('train_units.shard*.jsonl')):
    allrows += [json.loads(x) for x in p.open() if x.strip()]
allrows.sort(key=lambda x:x['_pf_idx'])
bad=sum(bool(x.get('error')) for x in allrows)
assert bad == 0 and len(allrows) > 100000, (len(allrows), bad)
with (d/'train_units.jsonl').open('w') as f:
    for x in allrows: f.write(json.dumps(x)+'\n')
print('merged', len(allrows), 'bad', bad)
PY
fi

FIT_UNITS=$UNITS/train_units_fit.jsonl
EVAL_UNITS=$UNITS/eval_units_fixed16.jsonl
if [ ! -s "$FIT_UNITS" ] || [ ! -s "$EVAL_UNITS" ]; then
  "$PY" - "$UNITS/train_units.jsonl" "$FIT_UNITS" "$EVAL_UNITS" <<'PY'
import json, sys
src, fit, val = sys.argv[1:]
rows = [json.loads(x) for x in open(src, encoding='utf-8') if x.strip()]
n = len(rows)
val_idx = {int((i + 0.5) * n / 16) for i in range(16)}
with open(fit, 'w', encoding='utf-8') as fo, open(val, 'w', encoding='utf-8') as vo:
    for i, row in enumerate(rows):
        (vo if i in val_idx else fo).write(json.dumps(row) + '\n')
assert sum(1 for _ in open(val)) == 16
print('split', n - 16, 16)
PY
fi

LAST=$TRAIN/ckpts/last.pt
RESUME=(); [ -s "$LAST" ] && RESUME=(--resume "$LAST")
CUDA_VISIBLE_DEVICES=4,5,6 "$PY" -m torch.distributed.run --standalone --nproc_per_node=3 "$CODE/train_stage1.py" \
  --units "$FIT_UNITS" --out "$TRAIN" \
  --max_steps 0 --warmup_steps 20000 --lr 7.5e-5 \
  --batch_size 4 --grad_accum 8 --num_workers 8 --max_frames 0 \
  --save_every 2000 --log_every 20 "${RESUME[@]}"
