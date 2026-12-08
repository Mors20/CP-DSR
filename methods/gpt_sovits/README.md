# GPT-SoVITS

Implementation directories:

- [backbones/gpt_sovits_ctc/src](../../src/cpdsr/backbones/gpt_sovits_ctc/src/)

See [runtime configuration](../../docs/RELOCATION.md) and
[environment profiles](../../environments/README.md).

## TORGO utterance-held-out

Stage-3 inference loads the Stage-2 adaptor and the Stage-3 semantic generator:

```bash
R="$PWD"
P="$R/.runtime/CP-DSR"
GPU=0 PYTHON=.runtime/conda_envs/seedvc/bin/python \
  STAGE2="${STAGE2:?Set STAGE2 to your local training output}" \
  FRONTEND="${FRONTEND:?Set FRONTEND to your local training output}" \
  bash "$P/backbones/gpt_sovits_ctc/scripts/evaluate_stage3.sh" \
  "${STAGE3:?Set STAGE3 to your local training output}" \
  "$R/outputs/gpt_sovits_stage3"
```

Frozen T2S, SoVITS and Chinese HuBERT components are required under
`pretrained/gpt_sovits/`; runtime configuration links them into the upstream
package. For Stage 2 use `scripts/evaluate.sh`. 

Training uses `scripts/train_stage2.sh` and `scripts/train_stage3.sh`, with
explicit GPU allocation and a separate output directory.

## Independent training commands

From the configured release root, set the GPU and environment variables described above.

Stage 2:

```bash
PKG="$PWD/.runtime/CP-DSR/backbones/gpt_sovits_ctc"
bash "$PKG/scripts/train_stage2.sh"
```

Stage 3 (set `STAGE2` to the completed Stage 2 weights):

```bash
STAGE2="$STAGE2" bash "$PKG/scripts/train_stage3.sh"
```
