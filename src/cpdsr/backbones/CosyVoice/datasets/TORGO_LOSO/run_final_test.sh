#!/usr/bin/env bash
set -euo pipefail
FOLD="${1:?usage: run_final_test.sh F01 stage2|stage3}"
STAGE="${2:?}"
REL="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CKPT="${CHECKPOINT:?Set CHECKPOINT to the model matching this LOSO data protocol}"
BASE="$REL/results/loso_final/$FOLD/$STAGE"
test -f "$CKPT"
mkdir -p "$BASE"
printf 'seed\twer\n' > "$BASE/draws.tsv"
for SEED in 12000 22000 32000; do
  OUT="$BASE/seed_$SEED"
  GPU="${GPU:-0}" bash "$REL/datasets/TORGO_LOSO/infer_and_score.sh" "$FOLD" "$CKPT" test "$OUT" "$SEED"
  WER=$(grep '^ALL ' "$OUT/wer.log" | sed -E 's/.*WER=([0-9.]+).*/\1/')
  printf '%s\t%s\n' "$SEED" "$WER" | tee -a "$BASE/draws.tsv"
done
python - "$BASE/draws.tsv" "$BASE/summary.json" <<'PY'
import csv,json,statistics,sys
rows=list(csv.DictReader(open(sys.argv[1]),delimiter='\t'))
values=[float(row['wer']) for row in rows]
json.dump({'draws':rows,'mean':statistics.mean(values),'std':statistics.pstdev(values)},open(sys.argv[2],'w'),indent=2)
PY
