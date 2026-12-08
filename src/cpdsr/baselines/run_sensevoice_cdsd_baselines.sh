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

BASE=${CPDSR_RUNTIME}
P=$BASE/CP-DSR
E=$P/backbones/CosyVoice/datasets/CDSD
PY=$BASE/conda_envs/seedvc/bin/python
SCORER=$E/score_sensevoice_cer.py
OUT=$P/baselines/CDSD_sensevoice_eval

export HF_HOME=$BASE/hf_cache
export TRANSFORMERS_CACHE=$BASE/hf_cache
export MODELSCOPE_CACHE=/home/gongjia/.cache/modelscope
mkdir -p "$OUT"

adapt_asrtts() {
  local source=$1 output=$2
  "$PY" - "$source" "$output" <<'PY'
import json, sys
source, output = sys.argv[1:]
with open(output, "w", encoding="utf-8") as stream:
    for line in open(source, encoding="utf-8"):
        row = json.loads(line)
        stream.write(json.dumps({
            "wav": row["full_wav"],
            "ref": row.get("ref") or row.get("text_norm") or row.get("text"),
            "speaker": row.get("speaker") or row.get("group"),
            "utt_id": row.get("utt_id") or row.get("tag"),
        }, ensure_ascii=False) + "\n")
PY
}

ASR=$P/baselines/ASR-TTS/CDSD
adapt_asrtts "$ASR/zero_shot/recon/metadata.jsonl" "$OUT/asrtts_zero_metadata.jsonl"
adapt_asrtts "$ASR/finetuned/recon/metadata.jsonl" "$OUT/asrtts_lora_metadata.jsonl"

score() {
  local name=$1 metadata=$2 gpu=$3
  local root=$OUT/$name
  mkdir -p "$root"
  if [[ ! -f "$root/EVAL_COMPLETE" ]]; then
    CUDA_VISIBLE_DEVICES=$gpu "$PY" "$SCORER" \
      --metadata "$metadata" --out "$root/cer_sensevoice.json" \
      --batch 16 --device-id 0 > "$root/cer_sensevoice.log" 2>&1
    touch "$root/EVAL_COMPLETE"
  fi
}

queue6() {
  score original "$P/baselines/CDSD_reference_bounds/original/metadata.jsonl" 6
  score asrtts_zero "$OUT/asrtts_zero_metadata.jsonl" 6
  score unit_based "$P/baselines/Unit-based DSR/CDSD/results/test8701_final/metadata_for_wenet.jsonl" 6
}

queue7() {
  score oracle_piper "$P/baselines/CDSD_reference_bounds/oracle_piper/metadata.jsonl" 7
  score asrtts_lora "$OUT/asrtts_lora_metadata.jsonl" 7
  score flow_matching "$P/baselines/flow_matching_dsr_paperfaithful_v2/CDSD/results/test8701_step100000/recon/metadata_for_wenet.jsonl" 7
}

queue6 & p6=$!
queue7 & p7=$!
wait "$p6" "$p7"
touch "$OUT/ALL_COMPLETE"
