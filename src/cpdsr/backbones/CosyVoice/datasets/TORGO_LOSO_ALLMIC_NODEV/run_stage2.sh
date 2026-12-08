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

FOLD="${1:?usage: run_stage2.sh F01 GPU}"
GPU="${2:?usage: run_stage2.sh F01 GPU}"
P=${CP_DSR_ROOT:-${CPDSR_RUNTIME}/CP-DSR}
BASE=$(cd "$P/.." && pwd)
REL="$P/backbones/CosyVoice"
PYBIN=${PYBIN:-$BASE/conda_envs/seedvc/bin/python}
MAN="$P/datasets/TORGO/loso/severe_allmic_nodev/$FOLD"
FRONT="$P/checkpoints/torgo/loso/$FOLD/stage1_text"
OUT="$P/checkpoints/torgo/loso_allmic_nodev/$FOLD/cosyvoice/stage2"
STEPS=${STEPS:-0}
TRAIN_MD5=$($PYBIN -c "import hashlib;print(hashlib.md5(open('$MAN/train_stage2.jsonl','rb').read()).hexdigest())")

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$REL/src/common:$REL/src/stage2:$DATA_BASE/CosyVoice:$DATA_BASE/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CODEC_LM_PROJECT_ROOT="$BASE/maskgct_whisper_s2a" CODEC_LM_DATA_ROOT="$BASE/maskgct_whisper_s2a"
export TMPDIR="$BASE/jtmp"
mkdir -p "$OUT" "$TMPDIR"

cd "$REL/src/stage2"
exec "$PYBIN" train_prefix.py \
  --fold "$FOLD-allmic-nodev" --test_speaker "$FOLD" \
  --manifest_md5 "$TRAIN_MD5" --dev_manifest_md5 NONE \
  --lora_r 2 --lora_alpha 8 --gen_ctc_weight 0.3 --gen_ctc_ramp_steps 1000 --speech_weight 1.0 \
  --compress frame_average --text_case lower --frontend wav2vec --w2v_ckpt "$FRONT" \
  --cosy_root "$DATA_BASE/CosyVoice" --cosy_model "$DATA_BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --manifest "$MAN/train_stage2.jsonl" --val_manifest "$MAN/train_monitor64.jsonl" \
  --token_cache "$REL/.cache/loso/$FOLD/cosyvoice_token_cache_v6" \
  --trust_manifest --warmup 1000 --eval_every 1000 --sample_every 0 --log_every 50 --steps "$STEPS" \
  --milestone_every 1000 --max_tokens 8000 --max_bsz 16 --resume --out "$OUT"
