# VALL-E

Implementation directories:

- [backbones/VALL-E/src](../../src/cpdsr/backbones/VALL-E/src/)

See [runtime configuration](../../docs/RELOCATION.md) and
[environment profiles](../../environments/README.md).

## TORGO utterance-held-out

Stage 3 needs both adaptation files; it is not a replacement for the Stage-2
adaptor. From a configured release:

```bash
R="$PWD"
P="$R/.runtime/CP-DSR"
GPU=0 PY=.runtime/conda_envs/seedvc/bin/python \
  STAGE2="${STAGE2:?Set STAGE2 to your local training output}" \
  STAGE3="${STAGE3:?Set STAGE3 to your local training output}" \
  FRONTEND="${FRONTEND:?Set FRONTEND to your local training output}" \
  PRETRAINED="$R/pretrained/valle_v2" OUT="$R/outputs/valle_stage3" \
  bash "$P/backbones/VALL-E/scripts/evaluate_stage3.sh"
```

Provide the AR, NAR and SpeechTokenizer components in the pretrained model directory.
For Stage 2, use `scripts/evaluate.sh` with `CHECKPOINT` and `FRONTEND`.

Training uses `scripts/train_stage2.sh` and `scripts/run_stage3_grpo.sh`.
Specify GPU allocation and new output directories explicitly.

## Independent training commands

From the configured release root, set the GPU and environment variables described above.

Stage 2:

```bash
PKG="$PWD/.runtime/CP-DSR/backbones/VALL-E"
bash "$PKG/scripts/train_stage2.sh"
```

Stage 3 (set `STAGE2` to the completed Stage 2 weights):

```bash
STAGE2="$STAGE2" bash "$PKG/scripts/run_stage3_grpo.sh"
```
