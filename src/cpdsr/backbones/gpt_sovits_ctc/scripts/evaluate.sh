#!/usr/bin/env bash
set -euo pipefail

PKG=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT=$(cd "$PKG/../.." && pwd)
DATA_ROOT=${DATA_ROOT:-$(cd "$PROJECT/.." && pwd)}
GPT_SOVITS_ROOT=${GPT_SOVITS_ROOT:-$DATA_ROOT/GPT-SoVITS}
PYTHON=${PYTHON:-$DATA_ROOT/conda_envs/seedvc/bin/python}
OUT=${OUT:-$PKG/results/reproduced_full_noprompt_ctc_predicted_phone}

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${GPT_SOVITS_HF_HOME:-$DATA_ROOT/hf_cache}
export TRANSFORMERS_CACHE=${GPT_SOVITS_TRANSFORMERS_CACHE:-$HF_HOME/transformers}
mkdir -p "$OUT" "$PKG/cache/semantic_v2" "$TRANSFORMERS_CACHE"

"$PYTHON" "$PKG/src/evaluate_gpt_sovits_ctc_ar.py" \
  --cpdsr_root "$PKG/shared" \
  --gpt_sovits "$GPT_SOVITS_ROOT" \
  --gpt_ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/t2s.ckpt" \
  --sovits_ckpt "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/sovits.pth" \
  --hubert "$GPT_SOVITS_ROOT/GPT_SoVITS/pretrained_models/chinese-hubert-base" \
  --frontend_ckpt "${FRONTEND:-$PKG/../../checkpoints/torgo/utterance_heldout/stage1_phoneme}" \
  --checkpoint "${STAGE2:-$PKG/../../checkpoints/torgo/utterance_heldout/gpt_sovits/stage2/model.pt}" \
  --prompt_manifest "$PKG/manifests/pairs_train_os_filt04.jsonl" \
  --test_manifest "$PKG/manifests/pairs_val_torgo_path_filt04.jsonl" \
  --semantic_cache "$PKG/cache/semantic_v2" \
  --out "$OUT" --prompt_strategy longest_target \
  --semantic_source predicted --decoder_phone_mode ctc_predicted \
  --max_new_tokens 600

"$PYTHON" "$PKG/src/score_light_whisper.py" \
  --metadata "$OUT/metadata.jsonl" \
  --output "$OUT/whisper_score.json" \
  --download_root "$DATA_ROOT/hf_cache/xdg/whisper" --device cuda

date -Is > "$OUT/COMPLETE"
