#!/bin/bash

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

# Release config A (frozen frontend): frame_average compression, LoRA r2, GenCTC 0.3, 30k steps.
# Flags are byte-equivalent to the historical run_A_fr.sh; only the code paths (CP-DSR release
# tree) and the output dir (ckpt_prefix_ua_A_rel) differ. Data/ckpt paths are UNCHANGED.
cd ${CPDSR_RUNTIME}/CP-DSR/stage2_prefix
D=${CPDSR_RUNTIME}/maskgct_whisper_s2a
REL=${CPDSR_RUNTIME}/CP-DSR
PY=${CPDSR_RUNTIME}/conda_envs/seedvc/bin/python
export PYTHONPATH="$REL/core:$REL/stage2_prefix:${CPDSR_RUNTIME}/CosyVoice:${CPDSR_RUNTIME}/CosyVoice/third_party/Matcha-TTS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CODEC_LM_PROJECT_ROOT="$D" CODEC_LM_DATA_ROOT="$D" TMPDIR=${CPDSR_RUNTIME}/jtmp
TRAIN_MANIFEST="${TRAIN_MANIFEST:-$D/piper_tgt/pairs_train_official.jsonl}"
VAL_MANIFEST="${VAL_MANIFEST:-$CPDSR_RUNTIME/CP-DSR/protocols/uaspeech/dev.jsonl}"
FRONT="$D/ckpt_wavlmctc_uaframe_m2"
OUT="$D/ckpt_prefix_ua_A_rel"; EXTRA=""
if [ "$1" = "smoke" ]; then OUT="${CPDSR_RUNTIME}/_smokeA_rel"; EXTRA="--smoke --no_save --eval_every 999999 --sample_every 999999 --steps 4"; fi
exec $PY train_prefix.py \
  --lora_r 2 --lora_alpha 8 --gen_ctc_weight 0.3 --gen_ctc_ramp_steps 1000 --speech_weight 1.0 \
  --compress frame_average --text_case lower --frontend wav2vec \
  --w2v_ckpt "$FRONT" --init_ckpt "$D/ckpt_prefix_base/init_adapt.pt" \
  --cosy_root ${CPDSR_RUNTIME}/CosyVoice --cosy_model "$D/pretrained_models/CosyVoice2-0.5B" \
  --manifest "$TRAIN_MANIFEST" \
  --val_manifest "$VAL_MANIFEST" \
  --token_cache "$D/cosyvoice_token_cache_v6" \
  --trust_manifest --warmup 1000 --eval_every 2000 --log_every 50 --steps 0 --milestone_every 2000 \
  --max_tokens 8000 --max_bsz 12 \
  --resume $EXTRA \
  --out "$OUT"
