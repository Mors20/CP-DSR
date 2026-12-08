# Flow-Matching DSR

Implementation directories:

- [baselines/flow_matching_dsr](../../src/cpdsr/baselines/flow_matching_dsr/)
- [unit extraction and paired-duration variant](../../src/cpdsr/baselines/flow_matching_dsr_paperfaithful_v2/)

Components are WavLM-large, an L21/k=512 clustering model, the trained
flow generator and BigVGAN-16k. Unit caches are regenerated, not distributed.
`extract_wavlm_l21_units.py --convert_only` reads the local clustering model
from `--out_dir/wavlm_large_l21_k512.joblib`; link it from
`pretrained/flow_units/wavlm_large_l21_k512.joblib` before extraction. Pass
`--model_id <release>/pretrained/wavlm_large` to use local SSL weights.

For patient-voice inference after configuring runtime:

```bash
RELEASE="$PWD"
RUNTIME="$RELEASE/.runtime"
PKG="$RUNTIME/CP-DSR/baselines/flow_matching_dsr"
GPU_IDS=0 UNITS="$RUNTIME/CP-DSR/protocol_features/torgo_utterance/valid_units.jsonl" \
  OUT=outputs/new_output \
  bash "$PKG/patient_voice_adaptation/run_final_eval.sh"
```

Inference uses source duration and CFG 3.0. For Stage 2 training, use `patient_voice_adaptation/run_stage2.sh` with three GPUs. The CDSD and LOSO launchers are in `flow_matching_dsr_paperfaithful_v2/CDSD/` and `LOSO/`.

See [runtime configuration](../../docs/RELOCATION.md) and
[environment profiles](../../environments/README.md).

## Manual LOSO fold

Training (define `FOLD` and allocate GPUs before launch):
```bash
PKG="$PWD/.runtime/CP-DSR/baselines/flow_matching_dsr_paperfaithful_v2"
PHASE=train bash "$PKG/LOSO/run_fold.sh" "$FOLD" "$GPUS"
```

Evaluation:
```bash
PHASE=eval bash "$PKG/LOSO/run_fold.sh" "$FOLD" "$GPUS"
```

## TORGO held-out units

Run from the release root in the configured environment:

```bash
R="$PWD"; B="$R/.runtime"; P="$B/CP-DSR"; M="$P/protocols/torgo_utterance"
U="$P/protocol_features/torgo_utterance"
mkdir -p "$U"
cp "$R/pretrained/flow_units/wavlm_large_l21_k512.joblib" "$U/"
"$B/conda_envs/seedvc/bin/python" "$P/baselines/flow_matching_dsr_paperfaithful_v2/extract_wavlm_l21_units.py" \
  --train_manifest "$M/train.jsonl" --val_manifest "$M/test.jsonl" --out_dir "$U" \
  --model_id "$R/pretrained/wavlm_large" --layer 21 --k 512 --device cuda:0 --no_vad --convert_only --split both
```

`train_units.jsonl` is the training input to pseudo-target pairing. The extractor's `valid_units.jsonl` is the input to the separate final inference command.
