#!/usr/bin/env bash
set -euo pipefail

BASE=$(cd "$(dirname "$0")/.." && pwd)
AUTODL_TMP=${AUTODL_TMP:-$(cd "$BASE/../../.." && pwd)}
PY=${PY:-$AUTODL_TMP/conda_envs/seedvc/bin/python}
GPUS=${GPUS:-1,2,3}
NPROC=${NPROC:-3}
OUT=${OUT:-$BASE/checkpoints/stage3_grpo_fullar_whisper_g4}
PRETRAINED=${PRETRAINED:-$BASE/checkpoints/pretrained/Amphion_VALLE_V2}
WHISPER_CACHE=${WHISPER_CACHE:-$BASE/checkpoints/reward_whisper}

mkdir -p "$OUT" "$BASE/cache/speechtoken" "$BASE/cache/huggingface"
export CUDA_VISIBLE_DEVICES=$GPUS
export PYTHONPATH="$BASE/src:$BASE/shared/core:$BASE/shared/stage2_prefix:$BASE/third_party/Amphion:${PYTHONPATH:-}"
export HF_HOME=${VALL_E_HF_HOME:-$BASE/cache/huggingface}
export TRANSFORMERS_NO_TF=1 USE_TF=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
unset TRANSFORMERS_CACHE

EXTRA_ARGS=()
if [[ ${SMOKE:-0} == 1 ]]; then
  EXTRA_ARGS+=(--smoke)
fi

exec "$PY" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" \
  "$BASE/src/train_stage3_grpo.py" \
  --cpdsr_root "$BASE" \
  --amphion_root "$BASE/third_party/Amphion" \
  --manifest "$BASE/manifests/pairs_train_torgo_only.jsonl" \
  --frontend_ckpt "${FRONTEND:-$BASE/../../checkpoints/torgo/utterance_heldout/stage1_phoneme}" \
  --ar_ckpt "$PRETRAINED/valle_ar.bin" \
  --nar_ckpt "$PRETRAINED/valle_nar.bin" \
  --codec_dir "$PRETRAINED/speechtokenizer_hubert_avg" \
  --stage2_ckpt "${STAGE2:-$BASE/../../checkpoints/torgo/utterance_heldout/valle/stage2/model.pt}" \
  --token_cache "$BASE/cache/speechtoken" \
  --whisper_cache "$WHISPER_CACHE" \
  --out "$OUT" --steps 0 --resume \
  --group_size 4 --utts_per_step 4 \
  --temperature 0.8 --top_k 25 --top_p 0.95 \
  --min_tokens 5 --max_tokens 240 --max_ref_words 4 \
  --lr 1e-6 \
  --reward_asr small --save_every 250 --log_every 5 \
  "${EXTRA_ARGS[@]}" "$@"
