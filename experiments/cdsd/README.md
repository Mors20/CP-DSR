# CDSD Part B

Mandarin Part B uses speakers 01/04/06/08/09/12/20. Speaker 02 is excluded.

## Methods

- [CosyVoice](../../methods/cosyvoice/README.md)
- [ASR-TTS](../../methods/asr_tts/README.md)
- [Unit-based DSR](../../methods/unit_based/README.md)
- [Flow-Matching DSR](../../methods/flow_matching/README.md)

## Data and execution

Map the `CDSD` source directory and `CDSD_Piper_targets_zh` target directory in `data_paths`. The CDSD-only train, dev and test lists are `manifests/protocols.v1/cdsd/{train,dev,test}.jsonl`. The test list contains 8,701 utterances.

For Mandarin Stage 1, run from the configured release root:

```bash
B="$PWD/.runtime"
M="$PWD/manifests/protocols.v1/cdsd"
PY="$B/conda_envs/seedvc/bin/python"
python scripts/cosyvoice_entry.py --runtime "$B" --python "$PY" --dataset cdsd --stage stage1 --devices 0 -- \
  --train_manifest "$M/train.jsonl" --dev_manifest "$M/dev.jsonl" \
  --base "$PWD/pretrained/mandarin_wav2vec2" --out "$PWD/outputs/cdsd_stage1"
```

For Stage 2 and Stage 3, use the CDSD-only training manifests. These launchers use two and three GPUs respectively. After Stage 1 publishes `frontend-current`, stop it and start Stage 2 with that frontend:
```bash
D="$B/CP-DSR/backbones/CosyVoice/datasets/CDSD"
FRONTEND="$PWD/outputs/cdsd_stage1/frontend-current"
GPU_LIST=0,1 FRONTEND="$FRONTEND" OUT="$PWD/outputs/cdsd_stage2" \
  bash "$D/run_stage2_route_A_cdsd_lora32_gctc05.sh"
```

Start Stage 3 separately:

```bash
GPU_LIST=0,1,2 OUT="$PWD/outputs/cdsd_stage3_train" \
  INIT_CKPT="${STAGE2:?Set STAGE2 to your local training output}" bash "$D/run_stage3.sh"
```

To synthesize and score with your trained model:

```bash
OUT="$PWD/outputs/cdsd_stage3"
E="$B/CP-DSR/experiments/CDSD_CosyVoice"
python scripts/cosyvoice_entry.py --runtime "$B" --python "$PY" --dataset cdsd --stage infer --devices 0 -- \
  --checkpoint "${STAGE3:?Set STAGE3 to your local training output}" --frontend-checkpoint "${FRONTEND:?Set FRONTEND to your local training output}" \
  --manifest "$M/test.jsonl" --out "$OUT" --count 8701 --cosy-root "$B/CosyVoice" \
  --cosy-model "$PWD/pretrained/cosyvoice2" --token-cache "$PWD/outputs/cdsd_token_cache"
"$PY" "$E/score_wenet_cer.py" --experiment_root "$E" --metadata "$OUT/listening_set/metadata.jsonl" --out "$OUT/cer.json"
```

The score file reports micro CER, macro CER, utterance counts and per-speaker results. Follow the [WeNet setup](../../environments/README.md#wenet-for-mandarin) before scoring.
