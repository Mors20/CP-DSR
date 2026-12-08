#!/usr/bin/env bash
set -euo pipefail

PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(cd "$PKG/../.." && pwd)
DATA_ROOT=${DATA_ROOT:-$(cd "$PROJECT/.." && pwd)}
GPT_SOVITS_ROOT=${GPT_SOVITS_ROOT:-$DATA_ROOT/GPT-SoVITS}
PYTHON=${PYTHON:-$DATA_ROOT/conda_envs/seedvc/bin/python}
OUT=${OUT:-$PKG/runs/stage2_full_noprompt}

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${GPT_SOVITS_HF_HOME:-$DATA_ROOT/hf_cache}
export TRANSFORMERS_CACHE=${GPT_SOVITS_TRANSFORMERS_CACHE:-$HF_HOME/transformers}
mkdir -p "$OUT" "$PKG/cache/semantic_v2" "$TRANSFORMERS_CACHE"
EXTRA_ARGS=()
if [[ ${SMOKE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--smoke)
fi

exec "$PYTHON" "$PKG/src/train_gpt_sovits_ctc_ar.py" \
  --cpdsr_root "$PKG/shared" \
  --gpt_sovits "$GPT_SOVITS_ROOT" \
  --gpt_ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/t2s.ckpt" \
  --sovits_ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/sovits.pth" \
  --hubert "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/chinese-hubert-base" \
  --frontend_ckpt "${FRONTEND:-$PKG/../../checkpoints/torgo/utterance_heldout/stage1_phoneme}" \
  --train_manifest "$PKG/manifests/pairs_train_os_filt04.jsonl" \
  --val_manifest "$PKG/manifests/pairs_val_filt04.jsonl" \
  --semantic_cache "$PKG/cache/semantic_v2" \
  --out "$OUT" \
  --t2s_tuning full --prompt_mode none \
  --steps 0 --warmup 1000 --grad_accum 8 \
  --lr_audio 2e-4 --lr_t2s 2e-5 --lr_gctc 1e-3 \
  --gen_ctc_weight 0.3 --gen_ctc_ramp_steps 1000 \
  --log_every 25 --eval_every 250 --save_every 1000 \
  --val_rows 100 --seed 0 --resume \
  "${EXTRA_ARGS[@]}"
