# CosyVoice

Implementation directories:

- [experiments/TORGO_CosyVoice/code](../../src/cpdsr/experiments/TORGO_CosyVoice/code/)
- [backbones/CosyVoice/datasets/CDSD](../../src/cpdsr/backbones/CosyVoice/datasets/CDSD/)
- [experiments/UASpeech_CosyVoice](../../src/cpdsr/experiments/UASpeech_CosyVoice/)

See [runtime configuration](../../docs/RELOCATION.md) and
[environment profiles](../../environments/README.md).

## TORGO inference

From the release root after runtime configuration:

```bash
R="$PWD"
B="$R/.runtime"
P="$B/CP-DSR"
python scripts/cosyvoice_entry.py --runtime "$B" \
  --python .runtime/conda_envs/seedvc/bin/python --dataset torgo --stage infer --devices 0 -- \
  --ckpt "${STAGE3:?Set STAGE3 to your local training output}" \
  --w2v_ckpt "${FRONTEND:?Set FRONTEND to your local training output}" \
  --manifest "$R/manifests/protocols.v1/torgo_utterance/test.jsonl" \
  --cosy_root "$B/CosyVoice" --cosy_model "$R/pretrained/cosyvoice2" \
  --out "$R/outputs/cosyvoice_torgo"
```

Each JSONL row requires only `src`. For a single recording, replace
`--manifest ...` with `--source /path/to/patient.wav`. The source provides
both the content and speaker embedding. Decoding uses the model stop token
with a one-token minimum and a fixed 560-token maximum. Use an empty output
directory. For WER, run the TORGO scorer on that directory with
`--references` pointing to a JSONL containing the corresponding source paths
and reference transcripts. Reference-assisted decoding uses
`code/inference/infer_full.py` and is a separate inference protocol.

Use `--dataset cdsd` for the Chinese entry point, with `--checkpoint`,
`--frontend-checkpoint`, `--manifest`, `--out`, `--cosy-root`, `--cosy-model`,
`--token-cache` and `--count`. UASpeech uses the English argument names above
plus `--token_cache` with `--dataset uaspeech` and its own manifest and model paths.

## Training

Start each stage separately and stop it manually after a completed periodic save.

Use `scripts/cosyvoice_entry.py --dataset DATASET --stage stage1|stage2|stage3`
to inspect or invoke the corresponding dataset implementation. TORGO's
`experiments/TORGO_CosyVoice/scripts/run_stage2.sh` and `run_grpo.sh` retain
the training configuration; set `GPU`, `OUT` and `PYBIN` explicitly.
GRPO additionally requires `INIT_CKPT`, and the frontend is passed explicitly.

From the configured release root, train the TORGO text frontend and generator using:

```bash
R="$PWD"
B="$R/.runtime"
M="$R/manifests/protocols.v1/torgo_utterance"
PY="$B/conda_envs/seedvc/bin/python"
PKG="$B/CP-DSR/experiments/TORGO_CosyVoice"
python scripts/cosyvoice_entry.py --runtime "$B" --python "$PY" --dataset torgo --stage stage1 --devices 0 -- \
  --init_from "$R/pretrained/wavlm_large" --train_manifest "$M/train.jsonl" --val_manifest "$M/dev.jsonl" --out "$R/outputs/torgo_stage1"
FRONT="$R/outputs/torgo_stage1/frontend-current"
```

**Stage 2**

```bash
GPU=0 PYBIN="$PY" FRONTEND="$FRONT" OUT="$R/outputs/torgo_stage2" bash "$PKG/scripts/run_stage2.sh"
```

**Stage 3**

```bash
GPU=0 PYBIN="$PY" FRONTEND="$FRONT" OUT="$R/outputs/torgo_stage3" \
  INIT_CKPT="$R/outputs/torgo_stage2/last.pt" bash "$PKG/scripts/run_grpo.sh"
```
