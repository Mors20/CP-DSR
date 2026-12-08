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
FOLD=${1:?fold required}; GPU=${2:?gpu required}
ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR; A=$P/baselines/ASR-TTS; CV=$ROOT/CosyVoice
MODEL=$ROOT/maskgct_whisper_s2a/pretrained_models/CosyVoice2-0.5B
DATA=$A/cache/loso_cosyvoice_sft/$FOLD
PY=$ROOT/conda_envs/seedvc/bin/python
[[ -s "$DATA/PREPARED" ]] && exit 0
mkdir -p "$DATA"
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$CV:$CV/third_party/Matcha-TTS

$PY "$A/LOSO/prepare_cosyvoice_sft_manifest.py" \
  --train_manifest "$P/datasets/TORGO/loso/severe/$FOLD/train_stage3.jsonl" \
  --dev_manifest "$P/datasets/TORGO/loso/severe/$FOLD/dev.jsonl" \
  --output "$DATA" --fold "$FOLD"
$PY "$A/LOSO/prepare_cosyvoice_sft_config.py" \
  --base "$MODEL/cosyvoice2.yaml" --output "$DATA/cosyvoice2_sft.yaml" --epochs 0

for split in train dev; do
  d=$DATA/$split
  if ! D="$d" $PY - <<'PY' >/dev/null 2>&1
import os
from pathlib import Path
import torch

root = Path(os.environ["D"])
expected = {line.split(maxsplit=1)[0] for line in (root / "wav.scp").read_text().splitlines()}
actual = set(torch.load(root / "utt2embedding.pt", map_location="cpu"))
assert expected == actual
PY
  then
    rm -f "$d/utt2embedding.pt" "$d/spk2embedding.pt"
    $PY "$CV/tools/extract_embedding.py" --dir "$d" \
      --onnx_path "$MODEL/campplus.onnx" --num_thread 16
  fi
  if ! D="$d" $PY - <<'PY' >/dev/null 2>&1
import os
from pathlib import Path
import torch

root = Path(os.environ["D"])
expected = {line.split(maxsplit=1)[0] for line in (root / "wav.scp").read_text().splitlines()}
actual = set(torch.load(root / "utt2speech_token.pt", map_location="cpu"))
assert expected == actual
PY
  then
    rm -f "$d/utt2speech_token.pt"
    $PY "$CV/tools/extract_speech_token.py" --dir "$d" \
      --onnx_path "$MODEL/speech_tokenizer_v2.onnx" --num_thread 4
  fi
  $PY "$A/LOSO/make_cosyvoice_sft_parquet.py" \
    --src_dir "$d" --des_dir "$d/parquet" --rows_per_file 500
  [[ -s "$d/parquet/VALIDATED.json" ]]
done
printf 'fold=%s\ncompleted=%s\n' "$FOLD" "$(date -Is)" > "$DATA/PREPARED"
