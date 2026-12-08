#!/usr/bin/env bash
set -euo pipefail
FOLD="${1:?usage: run_stage3.sh F01 [smoke]}"
MODE="${2:-train}"
REL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_BASE="${DATA_BASE:-$(cd "$REL/../../.." && pwd)}"
PYBIN="${PYBIN:-$DATA_BASE/conda_envs/seedvc/bin/python}"
MAN="$REL/../../datasets/TORGO/loso/severe/$FOLD"
INIT_CKPT="${INIT_CKPT:?Set INIT_CKPT to a Stage-2 model matching this LOSO data protocol}"
OUT="$REL/../../checkpoints/torgo/loso/$FOLD/cosyvoice/stage3"
[[ "$MODE" == smoke ]] && INIT_CKPT="${INIT_CKPT_SMOKE:?set INIT_CKPT_SMOKE}" && OUT="$REL/results/loso_smoke/$FOLD/stage3"
MD5=$("$PYBIN" -c "import hashlib;print(hashlib.md5(open('$MAN/train_stage3.jsonl','rb').read()).hexdigest())")
DMD5=$("$PYBIN" -c "import hashlib;print(hashlib.md5(open('$MAN/dev.jsonl','rb').read()).hexdigest())")
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONPATH="$REL/src/stage3:$REL/src/inference:$REL/src/stage2:$REL/src/common:$DATA_BASE/CosyVoice:$DATA_BASE/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WHISPER_ROOT="${WHISPER_ROOT:-$DATA_BASE/hf_cache/xdg/whisper}"
export PATH="${FFMPEG_BIN_DIR:-$DATA_BASE/ffmpeg_bin}:$PATH"
export CODEC_LM_PROJECT_ROOT="$REL" CODEC_LM_DATA_ROOT="$DATA_BASE/maskgct_whisper_s2a" TMPDIR="$DATA_BASE/jtmp"
mkdir -p "$OUT"
EXTRA=()
[[ "$MODE" == smoke ]] && EXTRA+=(--smoke --save_every 1)
cd "$REL/src/stage3"
exec "$PYBIN" rl_grpo.py --init_ckpt "$INIT_CKPT" --out "$OUT" --resume \
  --fold "$FOLD" --test_speaker "$FOLD" --manifest_md5 "$MD5" --dev_manifest_md5 "$DMD5" \
  --manifest "$MAN/train_stage3.jsonl" --cosy_root "$DATA_BASE/CosyVoice" \
  --cosy_model "$DATA_BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" --n 4 --temp 0.8 --top_p 0.95 \
  --top_k 25 --lr 1e-5 --utts_per_step 4 --max_ref_words 4 --steps 0 \
  --reward_asr small --save_every 250 --log_every 10 "${EXTRA[@]}"
