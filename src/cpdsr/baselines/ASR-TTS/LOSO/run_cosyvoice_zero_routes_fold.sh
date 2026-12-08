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

FOLD=${1:?usage: run_cosyvoice_zero_routes_fold.sh <fold> <gpu>}
GPU=${2:?usage: run_cosyvoice_zero_routes_fold.sh <fold> <gpu>}
case "$FOLD" in F01|M01|M02|M04) ;; *) echo "invalid fold: $FOLD" >&2; exit 2;; esac

ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR
A=$P/baselines/ASR-TTS
DATA=$P/datasets/TORGO/loso/severe/$FOLD
MANIFEST=$DATA/test.jsonl
EXPECTED=$(wc -l < "$MANIFEST")
PY=$ROOT/conda_envs/seedvc/bin/python
WHISPER=$A/checkpoints/whisper_medium_base
# Keep the controlled utterance-held-out CosyVoice prompt unchanged.
PROMPT_WAV=$ROOT/LibriTTS/LibriTTS/train-clean-100/103/1241/103_1241_000000_000001.wav
PROMPT_TEXT="matthew Cuthbert is surprised"

export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TRANSFORMERS_NO_TF=1 USE_TF=0
export PYTHONPATH=$P:$A/scripts/cosyvoice:$ROOT/CosyVoice:$ROOT/CosyVoice/third_party/Matcha-TTS
export HF_HOME=$A/cache/huggingface XDG_CACHE_HOME=$A/cache/xdg TMPDIR=$A/cache/tmp
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$TMPDIR"

run_branch() {
  local name=$1 mode=$2
  local out=$A/results/loso/$FOLD/cosyvoice/$name
  local asr=$out/asr_pred.jsonl
  local recon=$out/cosyvoice_recon
  [[ -s "$out/COMPLETE" ]] && return 0
  mkdir -p "$out" "$recon"
  if [[ "$mode" == zero ]]; then
    $PY "$A/scripts/common/run_whisper_asr.py" \
      --manifest "$MANIFEST" --out_jsonl "$asr" --device cuda --seed 0 \
      --download_root "$WHISPER" --expected_rows "$EXPECTED"
  else
    cp -f "$A/results/loso/$FOLD/finetuned/asr_pred.jsonl" "$asr"
  fi
  $PY "$A/scripts/common/score_asr.py" "$asr" \
    --output "$out/source_asr_score.json" --expected_rows "$EXPECTED"
  $PY "$A/scripts/cosyvoice/run_cosyvoice_tts_corrected.py" \
    --asr_jsonl "$asr" --out_dir "$recon" \
    --prompt_wav "$PROMPT_WAV" --prompt_text "$PROMPT_TEXT" \
    --mode zero_shot --text_frontend false --seed 0 --seed_strategy process \
    --expected_rows "$EXPECTED" --resume
  $PY "$A/scripts/common/score_reconstruction.py" "$recon" \
    --whisper_model medium --download_root "$WHISPER" --device cuda \
    --pad_seconds 0.0 --seed 0 --expected_rows "$EXPECTED" \
    --out_json "$out/reconstruction_score.json"
  $PY "$A/LOSO/validate_cosyvoice_run.py" \
    --run_dir "$out" --expected_rows "$EXPECTED"
  printf 'fold=%s\nroute=%s\ncompleted=%s\n' \
    "$FOLD" "$name" "$(date -Is)" > "$out/COMPLETE"
}

run_branch asr_zero_tts_zero zero
run_branch asr_finetuned_tts_zero finetuned
