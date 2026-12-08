#!/usr/bin/env bash
set -euo pipefail

PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(cd "$PKG/../.." && pwd)
DATA_ROOT=${DATA_ROOT:-$(cd "$PROJECT/.." && pwd)}
GPT_SOVITS_ROOT=${GPT_SOVITS_ROOT:-$DATA_ROOT/GPT-SoVITS}
PYTHON=${PYTHON:-$DATA_ROOT/conda_envs/seedvc/bin/python}
OUT=${OUT:-$PKG/checkpoints/stage3_grpo_fullt2s_whisper_g4}

export CUDA_VISIBLE_DEVICES=${GPU:-1}
export HF_HOME=${GPT_SOVITS_HF_HOME:-$DATA_ROOT/hf_cache}
export TRANSFORMERS_CACHE=${GPT_SOVITS_TRANSFORMERS_CACHE:-$HF_HOME/transformers}
mkdir -p "$OUT" "$TRANSFORMERS_CACHE"

EXTRA_ARGS=()
[[ ${SMOKE:-0} == 1 ]] && EXTRA_ARGS+=(--smoke)

exec "$PYTHON" "$PKG/src/train_stage3_grpo.py" \
  --cpdsr-root "$PKG/shared" \
  --gpt-sovits "$GPT_SOVITS_ROOT" \
  --gpt-ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/t2s.ckpt" \
  --sovits-ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/sovits.pth" \
  --frontend-ckpt "${FRONTEND:-$PKG/../../checkpoints/torgo/utterance_heldout/stage1_phoneme}" \
  --stage2-checkpoint "${STAGE2:-$PKG/../../checkpoints/torgo/utterance_heldout/gpt_sovits/stage2/model.pt}" \
  --manifest "$PKG/manifests/pairs_train_torgo_only.jsonl" \
  --output "$OUT" \
  --whisper-cache "$PKG/checkpoints/reward_whisper" \
  --reward-model "${REWARD_MODEL:-small}" \
  --steps "${STEPS:-0}" --group-size "${GROUP_SIZE:-4}" \
  --utts-per-step "${UTTS_PER_STEP:-4}" --max-ref-words "${MAX_REF_WORDS:-4}" \
  --learning-rate "${LR:-1e-6}" \
  --temperature "${TEMPERATURE:-0.8}" --top-k "${TOP_K:-25}" --top-p "${TOP_P:-0.95}" \
  --min-tokens "${MIN_TOKENS:-5}" --max-tokens "${MAX_TOKENS:-240}" \
  --save-every "${SAVE_EVERY:-250}" --seed "${SEED:-0}" --resume \
  "${EXTRA_ARGS[@]}"
