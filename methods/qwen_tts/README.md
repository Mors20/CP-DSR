# Qwen-TTS

Implementation directories:

- [backbones/Qwen-TTS/src](../../src/cpdsr/backbones/Qwen-TTS/src/)

See [runtime configuration](../../docs/RELOCATION.md) and
[environment profiles](../../environments/README.md).

## TORGO utterance-held-out

From the release root, after configuring `.runtime`:

```bash
R="$PWD"
P="$R/.runtime/CP-DSR"
GPU=0 PYTHON=/path/to/qwen3tts/bin/python \
  CHECKPOINT="${STAGE3:?Set STAGE3 to your local training output}" \
  FRONTEND="${FRONTEND:?Set FRONTEND to your local training output}" \
  OUTPUT_DIR="$R/outputs/qwen_stage3" \
  bash "$P/backbones/Qwen-TTS/scripts/eval_heldout361.sh"
```

Use `stage2/model.pt` for Stage 2. The evaluator uses the fixed reference and
`x_vector_only` setting stored with the model. Install the base model and speech tokenizer under `pretrained/qwen3_tts/`.

Training launchers are `scripts/train_stage2_lora.sh` and
`scripts/run_stage3_grpo.sh` under the runtime package. Set `GPU` for Stage 2;
set `GPU_IDS` and `NPROC` for Stage 3. Set `OUTPUT_DIR` and the Python
environment explicitly. For LOSO, use
`backbones/common/TORGO_LOSO_ALLMIC_NODEV/job.py` with an explicit fold and model.

## Independent training commands

From the configured release root, set the GPU and environment variables described above.

Stage 2:

```bash
PKG="$PWD/.runtime/CP-DSR/backbones/Qwen-TTS"
bash "$PKG/scripts/train_stage2_lora.sh"
```

Stage 3 (set `STAGE2` to the completed Stage 2 weights):

```bash
STAGE2="$STAGE2" bash "$PKG/scripts/run_stage3_grpo.sh"
```
