#!/usr/bin/env bash
set -euo pipefail

BASE=$(cd "$(dirname "$0")/.." && pwd)
AUTODL_TMP=${AUTODL_TMP:-$(cd "$BASE/../../.." && pwd)}
PY=${PY:-$AUTODL_TMP/conda_envs/seedvc/bin/python}
GPU=${GPU:-0}
OUT=${OUT:-$BASE/runs/legacy_noprompt}
PRETRAINED=${PRETRAINED:-$BASE/checkpoints/pretrained/Amphion_VALLE_V2}

mkdir -p "$OUT" "$BASE/cache/speechtoken"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH="$BASE/src:$BASE/shared/core:$BASE/shared/stage2_prefix:$BASE/third_party/Amphion:${PYTHONPATH:-}"
export TRANSFORMERS_NO_TF=1 USE_TF=0
export HF_HOME=${VALL_E_HF_HOME:-$BASE/cache/huggingface}
unset TRANSFORMERS_CACHE
mkdir -p "$HF_HOME"

EXTRA_ARGS=()
if [[ ${SMOKE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--smoke)
fi

exec "$PY" "$BASE/src/train_valle_ctc_stage2.py" \
  --cpdsr_root "$BASE" \
  --amphion_root "$BASE/third_party/Amphion" \
  --train_manifest "$BASE/manifests/pairs_train_os_filt04.jsonl" \
  --val_manifest "$BASE/manifests/pairs_val_filt04.jsonl" \
  --frontend_ckpt "${FRONTEND:-$BASE/../../checkpoints/torgo/utterance_heldout/stage1_phoneme}" \
  --ar_ckpt "$PRETRAINED/valle_ar.bin" \
  --nar_ckpt "$PRETRAINED/valle_nar.bin" \
  --codec_dir "$PRETRAINED/speechtokenizer_hubert_avg" \
  --token_cache "$BASE/cache/speechtoken" \
  --out "$OUT" \
  --steps 0 --grad_accum 8 --warmup 1000 \
  --lr_audio 2e-4 --lr_full_ar 1e-5 --lr_ctc 1e-3 \
  --gen_ctc_weight 0.3 --eval_every 500 --val_rows 32 \
  --save_every 2500 --seed 0 --resume \
  --ar_only --full_ar --no_ar_prompt \
  --compressor_mode legacy --pblank_threshold 0.95 \
  "${EXTRA_ARGS[@]}"
