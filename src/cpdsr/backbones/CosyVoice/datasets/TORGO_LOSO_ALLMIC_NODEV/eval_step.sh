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

FOLD="${1:?usage: eval_step.sh F01 GPU CHECKPOINT}"
GPU="${2:?usage: eval_step.sh F01 GPU CHECKPOINT}"
CKPT="${3:?usage: eval_step.sh F01 GPU CHECKPOINT}"
P=${CP_DSR_ROOT:-${CPDSR_RUNTIME}/CP-DSR}
BASE=$(cd "$P/.." && pwd)
REL="$P/backbones/CosyVoice"
PYBIN=${PYBIN:-$BASE/conda_envs/seedvc/bin/python}
MAN="$P/datasets/TORGO/loso/severe_allmic_nodev/$FOLD/test.jsonl"
PROMPT_JSON="$P/datasets/TORGO/loso/severe/fixed_piper_reference.json"
PROMPT=$($PYBIN -c "import json;print(json.load(open('$PROMPT_JSON'))['wav'])")
FRONT="$P/checkpoints/torgo/loso/$FOLD/stage1_text"
ROOT="$REL/results/loso_allmic_nodev/stage2_metrics/$FOLD"
OUT="$ROOT/model"
PARTIAL="$ROOT/.model.partial"

if [[ -s "$OUT/COMPLETE" ]] && grep -q '^ALL ' "$OUT/wer.log" 2>/dev/null; then
  exit 0
fi
rm -rf "$PARTIAL"
mkdir -p "$PARTIAL"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$REL/src/common:$REL/src/stage2:$REL/src/inference:$BASE/CosyVoice:$BASE/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WHISPER_ROOT=${WHISPER_ROOT:-$BASE/hf_cache/xdg/whisper}
export PATH="${FFMPEG_BIN_DIR:-$BASE/ffmpeg_bin}:$PATH"
export CODEC_LM_PROJECT_ROOT="$BASE/maskgct_whisper_s2a" CODEC_LM_DATA_ROOT="$BASE/maskgct_whisper_s2a"

cd "$REL/src/inference"
"$PYBIN" infer_full.py --ckpt "$CKPT" --manifest "$MAN" --out "$PARTIAL" \
  --w2v_ckpt "$FRONT" --spk_emb_wav "$PROMPT" --seed 12000 \
  --cosy_root "$BASE/CosyVoice" --cosy_model "$BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --token_cache "$REL/.cache/loso/$FOLD/cosyvoice_token_cache_v6" --speech_sampling 25
"$PYBIN" "$REL/src/evaluation/whisper_wer_torgo.py" "$PARTIAL" --references "$MAN" --whisper_model medium | tee "$PARTIAL/wer.log"
grep -q '^ALL ' "$PARTIAL/wer.log"
{
  printf 'fold=%s\nseed=12000\nsplit=test\ncheckpoint=%s\n' "$FOLD" "$CKPT"
  printf 'checkpoint_md5='; md5sum "$CKPT" | awk '{print $1}'
  printf 'completed='; date -Is
} > "$PARTIAL/COMPLETE"
rm -rf "$OUT"
mv "$PARTIAL" "$OUT"

