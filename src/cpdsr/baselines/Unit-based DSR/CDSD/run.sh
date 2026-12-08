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
BASE=${CPDSR_RUNTIME}; P=$BASE/CP-DSR; U="$P/baselines/Unit-based DSR"; R="$U/CDSD"
PY=$U/environment/venv/bin/python; TOK=$U/third_party/TokAN; M=$P/protocols/cdsd/train.jsonl
mkdir -p "$R/artifacts" "$R/checkpoints"; export CUDA_VISIBLE_DEVICES=7 PYTHONPATH="$TOK" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRANSFORMERS_CACHE="$U/assets/hf_cache/transformers"
RAW=$R/artifacts/train_collapsed.jsonl; CHAR=$R/artifacts/train_collapsed_char.jsonl
if [[ ! -s "$RAW" ]]; then
 "$PY" "$U/scripts/extract_token_pairs.py" --manifest "$M" --output "$RAW" --config "$TOK/checkpoints/default/tokan.model-only.yaml" --checkpoint "$TOK/checkpoints/default/quantizer.pt" --shard-id 0 --num-shards 1 --batch-size 8 --collapse --device cuda
fi
"$PY" "$R/scripts/prepare_unit_chars_cdsd.py" --input "$RAW" --output "$CHAR" --vocab "$R/artifacts/char_vocab.json"
"$PY" "$_cpdsr_here/scripts/verify_feature_membership.py" "$M" "$CHAR"
VS=$("$PY" -c "import json; print(len(json.load(open('$R/artifacts/char_vocab.json'))))")
"$PY" -m torch.distributed.run --standalone --nproc_per_node=1 \
 "$U/scripts/train_arlm_collapsed_ctc.py" --config "$TOK/checkpoints/default/tokan.model-only.yaml" --checkpoint "$TOK/checkpoints/default/arlm.pt" --torgo-cache "$CHAR" --libri-cache "$CHAR" --output-dir "$R/checkpoints" --phone-vocab-size "$VS" --epochs 0 --batch-size 1 --grad-accum 8 --num-workers 6 --lr 5e-5 --warmup-steps 200 --ctc-start .1 --ctc-end .5 --ctc-ramp-steps 500 --save-steps 500 --log-steps 10
touch "$R/COMPLETE"
