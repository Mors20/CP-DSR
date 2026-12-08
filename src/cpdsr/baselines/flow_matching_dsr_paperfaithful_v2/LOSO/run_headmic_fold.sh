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
FOLD=${1:?fold required}
GPU=${2:?gpu required}
ROOT=${CPDSR_RUNTIME}
P=$ROOT/CP-DSR
F=$P/baselines/flow_matching_dsr_paperfaithful_v2
L=$F/LOSO
PY=$ROOT/conda_envs/seedvc/bin/python
UNITS=$L/artifacts/headmic_test_units/$FOLD.jsonl
CKPT=$P/checkpoints/torgo/loso/$FOLD/baselines/flow_matching/ckpts/last.pt
OUT=$L/results_headmic/$FOLD
BIGVGAN=$P/baselines/ez_vc_torgo/assets/bigvgan_16khz
WHISPER=$P/baselines/ASR-TTS/checkpoints/whisper_medium_base
EXPECTED=$(wc -l < "$UNITS")
mkdir -p "$OUT/recon"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CUDA_VISIBLE_DEVICES=$GPU "$PY" "$F/eval_stage2_full.py" \
  --ckpt "$CKPT" --units "$UNITS" --out "$OUT/recon" \
  --bigvgan "$BIGVGAN" --shard_id 0 --num_shards 1 \
  --steps 32 --cfg_strength 3.0 --expected_rows "$EXPECTED" \
  > "$OUT/generate.log" 2>&1

STEP=$($PY -c "import torch; print(torch.load('$CKPT',map_location='cpu').get('step',0))")
OUT="$OUT" EXPECTED="$EXPECTED" STEP="$STEP" "$PY" - <<'PY'
import json, os
from pathlib import Path
out = Path(os.environ["OUT"])
expected = int(os.environ["EXPECTED"])
rows = []
for path in sorted((out / "recon").glob("metadata_shard*.jsonl")):
    rows.extend(json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
rows.sort(key=lambda row: row["index"])
assert len(rows) == expected and len({row["index"] for row in rows}) == expected
target = out / "recon" / ("metadata_step%s.jsonl" % os.environ["STEP"])
temp = target.with_suffix(".jsonl.tmp")
with temp.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
os.replace(temp, target)
PY

CUDA_VISIBLE_DEVICES=$GPU "$PY" \
  "$P/baselines/ASR-TTS/scripts/cosyvoice/score_whisper_torgo_robust.py" \
  "$OUT/recon" --whisper_model medium --download_root "$WHISPER" \
  --expected_rows "$EXPECTED" --out_json "$OUT/whisper_medium_wer.json" \
  > "$OUT/score.log" 2>&1

FOLD="$FOLD" CKPT="$CKPT" EXPECTED="$EXPECTED" STEP="$STEP" OUT="$OUT" "$PY" - <<'PY'
import hashlib, json, os
from pathlib import Path
ckpt = Path(os.environ["CKPT"])
h = hashlib.md5()
with ckpt.open("rb") as handle:
    for chunk in iter(lambda: handle.read(8 << 20), b""):
        h.update(chunk)
score = json.loads((Path(os.environ["OUT"]) / "whisper_medium_wer.json").read_text())
result = {
    "fold": os.environ["FOLD"],
    "protocol": "strict headMic test; historical LOSO Flow-Matching checkpoint",
    "checkpoint": str(ckpt),
    "checkpoint_step": int(os.environ["STEP"]),
    "checkpoint_md5": h.hexdigest(),
    "n": int(os.environ["EXPECTED"]),
    "summary": score["summary"],
}
out = Path(os.environ["OUT"]) / "RESULT.json"
temp = out.with_suffix(".json.tmp")
temp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
os.replace(temp, out)
(Path(os.environ["OUT"]) / "COMPLETE").write_text("complete\n", encoding="utf-8")
print(json.dumps(result, indent=2))
PY
