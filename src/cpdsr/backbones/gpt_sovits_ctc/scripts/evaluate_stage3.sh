#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 STAGE3_CHECKPOINT [OUTPUT_DIR]" >&2
  exit 2
fi
PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(cd "$PKG/../.." && pwd)
DATA_ROOT=${DATA_ROOT:-$(cd "$PROJECT/.." && pwd)}
GPT_SOVITS_ROOT=${GPT_SOVITS_ROOT:-$DATA_ROOT/GPT-SoVITS}
PYTHON=${PYTHON:-$DATA_ROOT/conda_envs/seedvc/bin/python}
STAGE3=$(readlink -f "$1")
OUT=${2:-$PKG/results/stage3_$(basename "${STAGE3%.pt}")}

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${GPT_SOVITS_HF_HOME:-$DATA_ROOT/hf_cache}
export TRANSFORMERS_CACHE=${GPT_SOVITS_TRANSFORMERS_CACHE:-$HF_HOME/transformers}
mkdir -p "$OUT" "$TRANSFORMERS_CACHE"
LIMIT_ARGS=()
if [[ ${SAMPLES:-0} -gt 0 ]]; then
  LIMIT_ARGS+=(--limit "$SAMPLES")
fi

"$PYTHON" "$PKG/src/evaluate_gpt_sovits_ctc_ar.py" \
  --cpdsr_root "$PKG/shared" --gpt_sovits "$GPT_SOVITS_ROOT" \
  --gpt_ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/t2s.ckpt" \
  --sovits_ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/sovits.pth" \
  --hubert "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/chinese-hubert-base" \
  --frontend_ckpt "${FRONTEND:-$PKG/../../checkpoints/torgo/utterance_heldout/stage1_phoneme}" \
  --checkpoint "${STAGE2:-$PKG/../../checkpoints/torgo/utterance_heldout/gpt_sovits/stage2/model.pt}" --stage3_checkpoint "$STAGE3" \
  --prompt_manifest "$PKG/manifests/pairs_train_os_filt04.jsonl" \
  --test_manifest "$PKG/manifests/pairs_val_torgo_path_filt04.jsonl" \
  --semantic_cache "$PKG/cache/semantic_v2" --out "$OUT" \
  --prompt_strategy longest_target --semantic_source predicted \
  --decoder_phone_mode ctc_predicted --max_new_tokens 600 \
  "${LIMIT_ARGS[@]}"

"$PYTHON" "$PKG/src/score_light_whisper.py" \
  --metadata "$OUT/metadata.jsonl" --output "$OUT/whisper_score.json" \
  --download_root "$DATA_ROOT/hf_cache/xdg/whisper" --device cuda
date -Is > "$OUT/COMPLETE"
