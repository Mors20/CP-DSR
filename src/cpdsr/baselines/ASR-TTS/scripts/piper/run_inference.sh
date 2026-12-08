#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BASELINE_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
MODE=${1:?usage: run_inference.sh <zero-shot|lora> [gpu] [output-dir]}
GPU=${2:-0}
OUT=${3:-$BASELINE_ROOT/runs/${MODE}}
PYTHON=${PYTHON:-python}

MANIFEST=${MANIFEST:-$BASELINE_ROOT/manifests/pairs_val_torgo_path_filt04.jsonl}
WHISPER_CACHE=${WHISPER_CACHE:-$BASELINE_ROOT/checkpoints/whisper_medium_base}
PIPER_MODEL=${PIPER_MODEL:-$BASELINE_ROOT/checkpoints/piper_en_US_lessac_medium/en_US-lessac-medium.onnx}
ADAPTER=${ADAPTER:-$BASELINE_ROOT/checkpoints/whisper_medium_torgo_only_lora}
EXPECTED_ROWS=${EXPECTED_ROWS:-$(wc -l < "$MANIFEST")}
COMMON=$BASELINE_ROOT/scripts/common
PIPER=$BASELINE_ROOT/scripts/piper

case "$MODE" in
  zero-shot) ADAPTER_ARGS=() ;;
  lora) ADAPTER_ARGS=(--adapter "$ADAPTER") ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac

for path in "$MANIFEST" "$WHISPER_CACHE/medium.pt" "$PIPER_MODEL" "$PIPER_MODEL.json"; do
  [[ -s "$path" ]] || { echo "missing required asset: $path" >&2; exit 3; }
done
if [[ "$MODE" == lora ]]; then
  [[ -s "$ADAPTER/adapter.pt" && -s "$ADAPTER/adapter_config.json" ]] || {
    echo "missing LoRA adapter under $ADAPTER" >&2; exit 3;
  }
fi

mkdir -p "$OUT"
mkdir -p "$BASELINE_ROOT/cache/huggingface" "$BASELINE_ROOT/cache/xdg" "$BASELINE_ROOT/cache/tmp"
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
export HF_HOME="$BASELINE_ROOT/cache/huggingface"
export XDG_CACHE_HOME="$BASELINE_ROOT/cache/xdg"
export TMPDIR="$BASELINE_ROOT/cache/tmp"
ASR=$OUT/asr_pred.jsonl
RECON=$OUT/piper_recon

"$PYTHON" "$COMMON/run_whisper_asr.py" \
  --manifest "$MANIFEST" --out_jsonl "$ASR" --device cuda --seed 0 \
  --download_root "$WHISPER_CACHE" --expected_rows "$EXPECTED_ROWS" \
  "${ADAPTER_ARGS[@]}"
"$PYTHON" "$COMMON/score_asr.py" "$ASR" \
  --output "$OUT/source_asr_score.json" --expected_rows "$EXPECTED_ROWS"
"$PYTHON" "$PIPER/run_piper_tts.py" \
  --asr_jsonl "$ASR" --out_dir "$RECON" --model "$PIPER_MODEL" \
  --expected_rows "$EXPECTED_ROWS"
"$PYTHON" "$COMMON/score_reconstruction.py" "$RECON" \
  --whisper_model medium --download_root "$WHISPER_CACHE" \
  --device cuda --pad_seconds 0.0 --seed 0 --expected_rows "$EXPECTED_ROWS" \
  --out_json "$OUT/reconstruction_score.json"

"$PYTHON" "$COMMON/validate_run.py" --run_dir "$OUT" \
  --expected_rows "$EXPECTED_ROWS"
printf 'complete\n' > "$OUT/reproduction.done"
echo "ASR-TTS $MODE complete: $OUT"
