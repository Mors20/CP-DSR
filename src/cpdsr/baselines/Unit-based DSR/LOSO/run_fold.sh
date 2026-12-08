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
FOLD=${1:?fold required}
GPU=${2:?gpu required}
ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR
U="$P/baselines/Unit-based DSR"
L=$U/LOSO
TOKAN=$U/third_party/TokAN
PRETRAIN=$TOKAN/checkpoints/default
PY=$U/environment/venv/bin/python
CACHE=$L/artifacts/$FOLD
CKPT=$P/checkpoints/torgo/loso/$FOLD/unit_based
OUT=$L/results/$FOLD
TEST=$P/datasets/TORGO/loso/severe/$FOLD/test.jsonl
EXPECTED=$(wc -l < "$TEST")
mkdir -p "$CKPT" "$OUT/wavs" "$L/logs/$FOLD"
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$TOKAN
export TRANSFORMERS_CACHE=$U/assets/hf_cache/transformers
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8

case ${PHASE:?set PHASE=train or eval} in
train)
  "$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$P/protocols/torgo_loso/$FOLD/train.jsonl" "$CACHE/train_torgo.jsonl" "$CACHE/train_libri.jsonl"
  resume=()
  [[ -s "$CKPT/last.pt" ]] && resume=(--resume "$CKPT/last.pt")
  "$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
    "$U/scripts/train_arlm_collapsed_ctc.py" \
    --config "$PRETRAIN/tokan.model-only.yaml" \
    --checkpoint "$PRETRAIN/arlm.pt" \
    --torgo-cache "$CACHE/train_torgo.jsonl" \
    --libri-cache "$CACHE/train_libri.jsonl" --output-dir "$CKPT" \
    --phone-vocab-size 41 --epochs 0 --batch-size 1 --grad-accum 24 \
    --num-workers 8 --lr 5e-5 --warmup-steps 200 \
    --ctc-start 0.1 --ctc-end 0.5 --ctc-ramp-steps 500 \
    --save-steps 500 --log-steps 10 "${resume[@]}"
  ;;
eval) ;;
*) exit 2 ;;
esac
[[ $PHASE == eval ]] || exit 0

"$PY" "$U/scripts/eval_batch.py" --manifest "$TEST" \
  --output-dir "$OUT/wavs" --metadata "$OUT/metadata.shard0.jsonl" \
  --reference-wav "$U/assets/fixed_train_piper_reference.wav" \
  --config "$PRETRAIN/tokan.model-only.yaml" \
  --lm-checkpoint "$CKPT/final_model.pt" \
  --quantizer-checkpoint "$PRETRAIN/quantizer.pt" \
  --hift-checkpoint "$PRETRAIN/hift.pt" \
  --shard-id 0 --num-shards 1 --beam-size 10 --n-timesteps 32 --max-token-ratio 5.0
"$PY" "$U/scripts/prepare_score_input.py" --eval-dir "$OUT"
"$PY" "$U/scripts/score_whisper_torgo.py" "$OUT/score_input" \
  --whisper_model medium --download_root "$U/assets/whisper" \
  --out_json "$OUT/whisper_medium_wer.json"
EXPECTED="$EXPECTED" OUT="$OUT" "$PY" - <<'PY'
import json, os
from pathlib import Path
out=Path(os.environ['OUT']); expected=int(os.environ['EXPECTED'])
meta=[json.loads(x) for x in (out/'metadata.shard0.jsonl').open() if x.strip()]
score=json.load((out/'whisper_medium_wer.json').open())['summary']['ALL']
assert len(meta)==expected and not any(x.get('error') for x in meta), (len(meta), expected)
assert score['n']==expected and score['missing']==0, score
PY
printf 'fold=%s\ncompleted=%s\n' "$FOLD" "$(date -Is)" > "$OUT/COMPLETE"
