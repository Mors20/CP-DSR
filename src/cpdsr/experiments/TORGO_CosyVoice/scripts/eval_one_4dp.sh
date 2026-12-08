#!/usr/bin/env bash
# Run one explicitly supplied model and retain its audio and metrics.
set -euo pipefail
: "${CKPT:?Set CKPT to the model to evaluate}"
: "${OUT:?Set OUT to a new output directory}"
: "${GPU:?Set GPU to an available device}"
REL="${REL:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_BASE="${DATA_BASE:-$(cd "$REL/../../.." && pwd)}"
PYBIN="${PYBIN:-$DATA_BASE/conda_envs/seedvc/bin/python}"
VAL="${VAL:-$REL/manifests/pairs_val_torgo_path_filt04.jsonl}"
FRONTEND="${FRONTEND:-$REL/../../checkpoints/torgo/utterance_heldout/stage1_text}"
COSY_ROOT="${COSY_ROOT:-$DATA_BASE/CosyVoice}"
COSY_MODEL="${COSY_MODEL:-$DATA_BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B}"
test -f "$CKPT"
test -f "$FRONTEND/model.safetensors"
test -f "$VAL"
if [[ -e "$OUT" ]]; then
    echo "Refusing to overwrite output: $OUT" >&2
    exit 2
fi
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$REL/code/core:$REL/code/stage2_prefix:$REL/code/inference:$COSY_ROOT:$COSY_ROOT/third_party/Matcha-TTS:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0
export CODEC_LM_PROJECT_ROOT="$DATA_BASE/maskgct_whisper_s2a"
export CODEC_LM_DATA_ROOT="$DATA_BASE/maskgct_whisper_s2a"
"$PYBIN" -B "$REL/code/inference/infer_full.py" \
    --ckpt "$CKPT" --manifest "$VAL" --out "$OUT" \
    --w2v_ckpt "$FRONTEND" --cosy_root "$COSY_ROOT" --cosy_model "$COSY_MODEL" \
    --token_cache "${TOKEN_CACHE:-$OUT/token_cache}" --speech_sampling 25
"$PYBIN" -B "$REL/code/eval/whisper_wer_torgo.py" "$OUT" --references "$VAL"
