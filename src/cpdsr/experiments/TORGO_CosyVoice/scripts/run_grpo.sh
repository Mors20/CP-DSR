#!/bin/bash
set -eu
REL="${REL:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_BASE="${DATA_BASE:-$(cd "$REL/../../.." && pwd)}"
M="${M:-$DATA_BASE/maskgct_whisper_s2a}"
PYBIN="${PYBIN:-$DATA_BASE/conda_envs/seedvc/bin/python}"
: "${INIT_CKPT:?set INIT_CKPT to an explicit Stage-2 checkpoint}"
OUT="${OUT:-$REL/results/ckpt_rl_torgo_v2}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONPATH="$REL/code/stage3_grpo:$REL/code/inference:$REL/code/stage2_prefix:$REL/code/core:$DATA_BASE/CosyVoice:$DATA_BASE/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CODEC_LM_PROJECT_ROOT="$REL" CODEC_LM_DATA_ROOT="$M" TMPDIR=$DATA_BASE/jtmp
cd "$REL/code/stage3_grpo"
exec "$PYBIN" rl_grpo.py --init_ckpt "$INIT_CKPT" --out "$OUT" \
  --w2v_ckpt "${FRONTEND:-$REL/../../checkpoints/torgo/utterance_heldout/stage1_text}" \
  --manifest "$REL/manifests/pairs_train_torgo_only.jsonl" \
  --cosy_root "$DATA_BASE/CosyVoice" --cosy_model "$DATA_BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --n 4 --temp 0.8 --top_p 0.95 --top_k 25 --lr 1e-5 \
  --utts_per_step 4 --max_ref_words 4 --steps 0 --reward_asr small \
  --save_every 250 --log_every 10 "$@"
