#!/usr/bin/env bash
set -euo pipefail
FOLD="${1:?usage: run_stage2.sh F01 [smoke]}"
MODE="${2:-train}"
REL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_BASE="${DATA_BASE:-$(cd "$REL/../../.." && pwd)}"
PYBIN="${PYBIN:-$DATA_BASE/conda_envs/seedvc/bin/python}"
MAN="$REL/../../datasets/TORGO/loso/severe/$FOLD"
FRONT="$REL/../../checkpoints/torgo/loso/$FOLD/stage1_text"
OUT="$REL/../../checkpoints/torgo/loso/$FOLD/cosyvoice/stage2"
[[ "$MODE" == smoke ]] && FRONT="$REL/results/loso_smoke/$FOLD/stage1_text" && OUT="$REL/results/loso_smoke/$FOLD/stage2"
MD5=$(python -c "import hashlib;print(hashlib.md5(open('$MAN/train_stage2.jsonl','rb').read()).hexdigest())")
DMD5=$(python -c "import hashlib;print(hashlib.md5(open('$MAN/dev.jsonl','rb').read()).hexdigest())")
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONPATH="$REL/src/common:$REL/src/stage2:$DATA_BASE/CosyVoice:$DATA_BASE/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CODEC_LM_PROJECT_ROOT="$DATA_BASE/maskgct_whisper_s2a" CODEC_LM_DATA_ROOT="$DATA_BASE/maskgct_whisper_s2a" TMPDIR="$DATA_BASE/jtmp"
EXTRA=()
[[ "$MODE" == smoke ]] && EXTRA+=(--smoke --sample_every 0 --steps 4)
mkdir -p "$OUT" "$DATA_BASE/jtmp"
cd "$REL/src/stage2"
exec "$PYBIN" train_prefix.py \
  --fold "$FOLD" --test_speaker "$FOLD" --manifest_md5 "$MD5" --dev_manifest_md5 "$DMD5" \
  --lora_r 2 --lora_alpha 8 --gen_ctc_weight 0.3 --gen_ctc_ramp_steps 1000 --speech_weight 1.0 \
  --compress frame_average --text_case lower --frontend wav2vec --w2v_ckpt "$FRONT" \
  --cosy_root "$DATA_BASE/CosyVoice" --cosy_model "$DATA_BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --manifest "$MAN/train_stage2.jsonl" --val_manifest "$MAN/dev.jsonl" \
  --token_cache "${TOKEN_CACHE:-${CACHE_ROOT:-$REL/.cache}/loso/$FOLD/cosyvoice_token_cache_v6}" \
  --trust_manifest --warmup 1000 --eval_every 1000 --log_every 50 --steps "${STEPS:-0}" \
  --milestone_every 1000 --max_tokens 8000 --max_bsz 16 --resume --out "$OUT" "${EXTRA[@]}"
