# Unit-based DSR

Implementation directories:

- [baselines/Unit-based DSR](../../src/cpdsr/baselines/Unit-based%20DSR/)

The released baseline uses the TokAN LM, a joint WavLM quantizer/flow decoder,
HiFT and a Resemblyzer speaker reference. After configuring the runtime, run:

```bash
RELEASE="$PWD"
RUNTIME="$RELEASE/.runtime"
PKG="$RUNTIME/CP-DSR/baselines/Unit-based DSR"
export CUDA_VISIBLE_DEVICES=0  # Choose an available GPU.
export PYTHONPATH="$PKG/third_party/TokAN${PYTHONPATH:+:$PYTHONPATH}"
"$RUNTIME/conda_envs/unit_based/bin/python" "$PKG/scripts/eval_batch.py" \
  --manifest "$RELEASE/manifests/protocols.v1/torgo_utterance/test.jsonl" \
  --output-dir outputs/new_output/wavs \
  --metadata outputs/new_output/metadata.jsonl \
  --reference-wav "$RELEASE/references/torgo/unit_fixed.wav" \
  --config "$RELEASE/pretrained/tokan/tokan.model-only.yaml" \
  --lm-checkpoint "${UNIT_MODEL:?Set UNIT_MODEL to your local training output}" \
  --quantizer-checkpoint "$RELEASE/pretrained/tokan/quantizer.pt" \
  --hift-checkpoint "$RELEASE/pretrained/tokan/hift.pt" \
  --ssl-model "$RELEASE/pretrained/wavlm_large" \
  --shard-id 0 --num-shards 1
```

See [runtime configuration](../../docs/RELOCATION.md) and
[environment profiles](../../environments/README.md).

## Manual LOSO fold

Training (define `FOLD` and allocate GPUs before launch):
```bash
PKG="$PWD/.runtime/CP-DSR/baselines/Unit-based DSR"
PHASE=train bash "$PKG/LOSO/run_fold.sh" "$FOLD" "$GPU"
```

Evaluation:
```bash
PHASE=eval bash "$PKG/LOSO/run_fold.sh" "$FOLD" "$GPU"
```

## TORGO held-out training cache

Use the same runtime and TokAN environment as for inference. Extract the cache in an empty output directory:

```bash
M="$RUNTIME/CP-DSR/protocols/torgo_utterance/train.jsonl"
D="$PKG/artifacts/token_cache_collapsed_phone"
PY="$RUNTIME/conda_envs/unit_based/bin/python"
mkdir -p "$D"
"$PY" "$PKG/scripts/extract_token_pairs.py" --manifest "$M" --output "$D/pairs.jsonl" --collapse \
  --config "$RELEASE/pretrained/tokan/tokan.model-only.yaml" --checkpoint "$RELEASE/pretrained/tokan/quantizer.pt" --shard-id 0 --num-shards 1
"$PY" "$PKG/scripts/prepare_phone_cache.py" --inputs "$D/pairs.jsonl" --output-dir "$D" --expected "$(wc -l < "$M")"
bash "$PKG/scripts/run_train.sh"
```
