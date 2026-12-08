#!/usr/bin/env bash
set -euo pipefail

BASE=$(cd "$(dirname "$0")/.." && pwd)
AUTODL_TMP=${AUTODL_TMP:-$(cd "$BASE/../../.." && pwd)}
PY=${PY:-$AUTODL_TMP/conda_envs/seedvc/bin/python}
GPU=${GPU:-0}
SAMPLES=${SAMPLES:-361}
PRETRAINED=${PRETRAINED:-$BASE/checkpoints/pretrained/Amphion_VALLE_V2}
WHISPER_CACHE=${WHISPER_CACHE:-$AUTODL_TMP/hf_cache/xdg/whisper}

: "${STAGE2:?Set STAGE2 to the Stage-2 model file}"
: "${STAGE3:?Set STAGE3 to the Stage-3 model file}"
: "${FRONTEND:?Set FRONTEND to the phoneme frontend directory}"
OUT=${OUT:-$BASE/results/stage3}

mkdir -p "$OUT" "$BASE/cache/huggingface"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH="$BASE/src:$BASE/shared/core:$BASE/shared/stage2_prefix:$BASE/third_party/Amphion:${PYTHONPATH:-}"
export HF_HOME=${VALL_E_HF_HOME:-$BASE/cache/huggingface}
export TRANSFORMERS_NO_TF=1 USE_TF=0
unset TRANSFORMERS_CACHE

"$PY" "$BASE/src/generate_stage3.py" \
  --cpdsr_root "$BASE" \
  --amphion_root "$BASE/third_party/Amphion" \
  --train_manifest "$BASE/manifests/pairs_train_os_filt04.jsonl" \
  --test_manifest "$BASE/manifests/pairs_val_torgo_path_filt04.jsonl" \
  --frontend_ckpt "$FRONTEND" \
  --ar_ckpt "$PRETRAINED/valle_ar.bin" \
  --nar_ckpt "$PRETRAINED/valle_nar.bin" \
  --codec_dir "$PRETRAINED/speechtokenizer_hubert_avg" \
  --stage2_ckpt "$STAGE2" \
  --stage3_ckpt "$STAGE3" \
  --token_cache "$BASE/cache/speechtoken" \
  --out "$OUT" --samples "$SAMPLES" --max_new_tokens 800 \
  --nar_condition_mode empty --temperature 0 --seed 1337

"$PY" "$BASE/src/score_whisper.py" \
  --metadata "$OUT/metadata.jsonl" \
  --output "$OUT/whisper_result.json" \
  --download_root "$WHISPER_CACHE" --model medium --device cuda
