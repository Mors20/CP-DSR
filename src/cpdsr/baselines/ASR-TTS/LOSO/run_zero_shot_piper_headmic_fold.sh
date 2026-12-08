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

FOLD=${1:?usage: run_zero_shot_piper_headmic_fold.sh <fold> <gpu>}
GPU=${2:?usage: run_zero_shot_piper_headmic_fold.sh <fold> <gpu>}
case "$FOLD" in F01|M01|M02|M04) ;; *) echo "invalid fold: $FOLD" >&2; exit 2;; esac

ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR
A=$P/baselines/ASR-TTS
PY=${PYTHON:-$ROOT/conda_envs/seedvc/bin/python}
SOURCE=$P/datasets/TORGO/loso/severe_allmic_nodev/$FOLD/test.jsonl
ARTIFACT=$A/LOSO/headmic_artifacts/$FOLD
MANIFEST=$ARTIFACT/test_headmic.jsonl
OUT=$A/results/loso_headmic/$FOLD/zero_shot_piper

mkdir -p "$ARTIFACT" "$OUT" "$A/logs/loso_headmic/$FOLD"
FOLD="$FOLD" SOURCE="$SOURCE" MANIFEST="$MANIFEST" ARTIFACT="$ARTIFACT" "$PY" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

fold = os.environ["FOLD"]
source = Path(os.environ["SOURCE"])
manifest = Path(os.environ["MANIFEST"])
artifact = Path(os.environ["ARTIFACT"])
rows = [json.loads(line) for line in source.open(encoding="utf-8") if line.strip()]
selected = [row for row in rows if row.get("mic") == "headMic"]
expected = {"F01": 118, "M01": 369, "M02": 387, "M04": 275}[fold]
assert len(selected) == expected, (fold, len(selected), expected)
assert {row.get("speaker") for row in selected} == {fold}
assert len({row["src"] for row in selected}) == expected
assert all(Path(row["src"]).is_file() for row in selected)
payload = "".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in selected)
temporary = manifest.with_suffix(".jsonl.tmp")
temporary.write_text(payload, encoding="utf-8")
temporary.replace(manifest)
audit = {
    "fold": fold,
    "source_manifest": str(source),
    "source_rows": len(rows),
    "selected_rows": expected,
    "selection": "mic == headMic and speaker == fold",
    "missing_src": 0,
    "manifest_md5": hashlib.md5(payload.encode()).hexdigest(),
}
(artifact / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit), flush=True)
PY

EXPECTED=$(wc -l < "$MANIFEST")
MANIFEST="$MANIFEST" EXPECTED_ROWS="$EXPECTED" PYTHON="$PY" \
  bash "$A/scripts/piper/run_inference.sh" zero-shot "$GPU" "$OUT"

FOLD="$FOLD" OUT="$OUT" MANIFEST="$MANIFEST" "$PY" - <<'PY'
import hashlib
import json
import os
from pathlib import Path

fold = os.environ["FOLD"]
out = Path(os.environ["OUT"])
manifest = Path(os.environ["MANIFEST"])
rows = [json.loads(line) for line in manifest.open() if line.strip()]
asr = json.load((out / "source_asr_score.json").open())
recon = json.load((out / "reconstruction_score.json").open())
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
    "asr": "Whisper-medium zero-shot",
    "tts": "Piper en_US-lessac-medium",
}
(out / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n")
(out / "COMPLETE").write_text(json.dumps(result) + "\n")
print(json.dumps(result, indent=2), flush=True)
PY
