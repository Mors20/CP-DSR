# UASpeech

## Methods

- [CosyVoice](../../methods/cosyvoice/README.md)

## B2 benchmark

The B1+B3 training blocks and B2 test block are represented under `manifests/protocols.v1/uaspeech/`. Use `test.jsonl` for the benchmark. Development is grouped by recording instance within B1+B3. B2 M4 is reserved for evaluation.

Run from the configured release root:

```bash
B="$PWD/.runtime"
P="$B/CP-DSR/experiments/UASpeech_CosyVoice"
M="$PWD/manifests/protocols.v1/uaspeech"
OUT="$PWD/outputs/uaspeech_inference"
python scripts/cosyvoice_entry.py --runtime "$B" --python "$B/conda_envs/seedvc/bin/python" \
  --dataset uaspeech --stage infer --devices 0 -- \
  --ckpt "${STAGE3:?Set STAGE3 to your local training output}" --w2v_ckpt "${FRONTEND:?Set FRONTEND to your local training output}" \
  --manifest "$M/test.jsonl" --out "$OUT" --cosy_root "$B/CosyVoice" \
  --cosy_model "$PWD/pretrained/cosyvoice2" --token_cache "$PWD/outputs/uaspeech_token_cache"
```

The Jasper scorer reads the inference metadata and the corresponding `{tag}_full.wav` files:

```bash
"$B/conda_envs/jasper/bin/python" "$P/eval/jasper_capped_wer.py" "$OUT" stage3 --metadata "$OUT"/metadata_step*.jsonl
```

## Independent training commands

Stage 1:
```bash
P="$PWD/.runtime/CP-DSR/experiments/UASpeech_CosyVoice"
OUT1="$PWD/outputs/uaspeech_stage1"
OUT="$OUT1" bash "$P/stage1_frontend/run_stage1.sh"
```

Stage 2:

Generate or verify the UASpeech Piper targets for train, dev and test before running Stage 2 or inference. Set `TARGET_DIR` to the directory mapped to `maskgct_whisper_s2a/piper_tgt` in the runtime configuration. This directory also contains the LibriTTS targets used by the mixed recipe.

```bash
python scripts/prepare_uaspeech_targets.py --directory "$TARGET_DIR" --voice "$PWD/pretrained/piper_en/en_US-lessac-medium.onnx"
```
```bash
FRONT="$OUT1/frontend-current"
OUT2="$PWD/outputs/uaspeech_stage2"
FRONT="$FRONT" OUT="$OUT2" bash "$P/stage2_prefix/run_stage2.sh"
```

Stage 3:
```bash
OUT3="$PWD/outputs/uaspeech_stage3"
INIT_CKPT="$OUT2/last.pt" W2V_CKPT="$FRONT" OUT="$OUT3" bash "$P/stage3_grpo/run_grpo.sh"
```
