#!/bin/bash
set -u
REL="${REL:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DATA_BASE="${DATA_BASE:-$(cd "$REL/../../.." && pwd)}"
M="${M:-$DATA_BASE/maskgct_whisper_s2a}"          # external data root (manifests point at piper_tgt/LibriTTS/TORGO wavs)
PYBIN="${PYBIN:-$DATA_BASE/conda_envs/seedvc/bin/python}"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
export PYTHONPATH="$REL/code/core:$REL/code/stage2_prefix:$DATA_BASE/CosyVoice:$DATA_BASE/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CODEC_LM_PROJECT_ROOT="$M" CODEC_LM_DATA_ROOT="$M" TMPDIR=$DATA_BASE/jtmp
mkdir -p $DATA_BASE/jtmp
FRONT="${FRONTEND:-$REL/../../checkpoints/torgo/utterance_heldout/stage1_text}"
OUT="${OUT:-$REL/results/ckpt_prefix_torgo_A_v2}"
EXTRA=""
if [ "${1:-}" = "smoke" ]; then OUT="$DATA_BASE/_smokeA_v2"; EXTRA="--smoke --no_save --eval_every 999999 --sample_every 999999 --steps 4"; fi
cd "$REL/code/stage2_prefix"
exec "$PYBIN" train_prefix.py \
  --lora_r 2 --lora_alpha 8 --gen_ctc_weight 0.3 --gen_ctc_ramp_steps 1000 --speech_weight 1.0 \
  --compress frame_average --text_case lower --frontend wav2vec \
  --w2v_ckpt "$FRONT" \
  --cosy_root "$DATA_BASE/CosyVoice" --cosy_model "$DATA_BASE/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B" \
  --manifest "$REL/manifests/pairs_train_os_filt04.jsonl" \
  --val_manifest "$REL/manifests/pairs_val_filt04.jsonl" \
  --token_cache "$REL/assets/cosyvoice_token_cache_v6" \
  --trust_manifest --warmup 1000 --eval_every 1000 --log_every 50 --steps ${STEPS:-0} --milestone_every ${MILE:-1000} \
  --max_tokens 8000 --max_bsz 16 \
  --resume $EXTRA \
  --out "$OUT"
