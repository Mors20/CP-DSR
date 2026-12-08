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

FOLD=${1:?usage: run_finetuned_piper_headmic_fold.sh <fold> <gpu>}
GPU=${2:?usage: run_finetuned_piper_headmic_fold.sh <fold> <gpu>}
case "$FOLD" in F01|M01|M02|M04) ;; *) echo "invalid fold: $FOLD" >&2; exit 2;; esac

ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR
A=$P/baselines/ASR-TTS
PY=${PYTHON:-$ROOT/conda_envs/seedvc/bin/python}
MANIFEST=$A/LOSO/headmic_artifacts/$FOLD/test_headmic.jsonl
ADAPTER=$P/checkpoints/torgo/loso/$FOLD/asr_tts/whisper_medium_lora/training/last
OUT=$A/results/loso_headmic/$FOLD/finetuned_piper
EXPECTED=$(wc -l < "$MANIFEST")

mkdir -p "$OUT"
rm -f "$OUT/COMPLETE"
MANIFEST="$MANIFEST" ADAPTER="$ADAPTER" EXPECTED_ROWS="$EXPECTED" PYTHON="$PY" \
  bash "$A/scripts/piper/run_inference.sh" lora "$GPU" "$OUT"

FOLD="$FOLD" OUT="$OUT" MANIFEST="$MANIFEST" ADAPTER="$ADAPTER" "$PY" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

fold = os.environ["FOLD"]
out = Path(os.environ["OUT"])
manifest = Path(os.environ["MANIFEST"])
adapter = Path(os.environ["ADAPTER"])
rows = [json.loads(line) for line in manifest.open(encoding="utf-8") if line.strip()]
asr = json.load((out / "source_asr_score.json").open(encoding="utf-8"))
recon = json.load((out / "reconstruction_score.json").open(encoding="utf-8"))
asr_all = asr.get("ALL", asr.get("summary", {}).get("ALL"))
recon_all = recon["summary"]["ALL"]
assert asr_all["n"] == len(rows)
assert recon_all["n"] == len(rows) and recon_all["missing"] == 0
result = {
    "fold": fold,
    "mic": "headMic",
    "n": len(rows),
    "asr_wer": asr_all["wer"],
    "reconstruction_wer": recon_all["wer"],
    "missing": recon_all["missing"],
    "test_manifest": str(manifest),
    "test_manifest_md5": hashlib.md5(manifest.read_bytes()).hexdigest(),
    "adapter": str(adapter),
    "adapter_md5": hashlib.md5((adapter / "adapter.pt").read_bytes()).hexdigest(),
    "asr": "Whisper-medium fold-specific LoRA",
    "tts": "Piper en_US-lessac-medium",
}
(out / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
(out / "COMPLETE").write_text(json.dumps(result) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2), flush=True)
PY
