# ASR-TTS

Whisper-medium transcribes each source recording. Piper or CosyVoice synthesizes the predicted text. The LoRA route adds the adapter for the same dataset and fold to Whisper before transcription.

## TORGO utterance-held-out

Run from the configured release root. Set GPU to an available device.

```bash
R="$PWD"
A="$R/.runtime/CP-DSR/baselines/ASR-TTS"
M="$R/manifests/protocols.v1/torgo_utterance"
export PYTHON="$R/.runtime/conda_envs/seedvc/bin/python"
export WHISPER_CACHE="$R/pretrained/whisper_medium"
export PIPER_MODEL="$R/pretrained/piper_en/en_US-lessac-medium.onnx"
export ADAPTER="${ASR_ADAPTER:?Set ASR_ADAPTER to your local training output}"
GPU=0
export MANIFEST="$M/test.jsonl"
export EXPECTED_ROWS=361
bash "$A/scripts/piper/run_inference.sh" zero-shot "$GPU" "$R/outputs/asr_zero"
bash "$A/scripts/piper/run_inference.sh" lora "$GPU" "$R/outputs/asr_lora"
```

Each output contains `asr_pred.jsonl`, synthesized audio in `piper_recon/`, and `reconstruction_score.json`. The reconstruction score uses Whisper-medium corpus WER. To train the TORGO-only adapter, use the same shell:

```bash
MANIFEST="$M/train_corpus.jsonl" bash "$A/scripts/piper/train.sh" "$GPU" "$R/outputs/asr_lora_train"
```

For a patient-conditioned CosyVoice run, pass the same transcripts to `scripts/cosyvoice/run_patient_conditioned_tts.py` with the patient reference map.

## TORGO LOSO

Set `FOLD` to F01, M01, M02 or M04. With the variables above:

```bash
FOLD=F01
export MANIFEST="$R/manifests/protocols.v1/torgo_loso/$FOLD/test.jsonl"
export ADAPTER="${ASR_ADAPTER:?Set ASR_ADAPTER to your local training output}"
EXPECTED_ROWS=$(wc -l < "$MANIFEST") bash "$A/scripts/piper/run_inference.sh" lora "$GPU" "$R/outputs/loso/$FOLD/asr_lora"
```

Fold-specific CosyVoice preparation, adaptation and synthesis scripts are in `LOSO/cosyvoice_sft_v2/`.

## CDSD

Use the Mandarin ASR and synthesis entry points with the CDSD adapter and Chinese voice. Starting in the release root:

```bash
R="$PWD"
B="$R/.runtime"
A="$B/CP-DSR/baselines/ASR-TTS/CDSD/scripts"
PY="$B/conda_envs/seedvc/bin/python"
E="$B/CP-DSR/experiments/CDSD_CosyVoice"
OUT="$R/outputs/cdsd_asr_lora"
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES=0 "$PY" "$A/run_whisper_asr_cdsd.py" \
  --manifest "$R/manifests/protocols.v1/cdsd/test.jsonl" --out "$OUT/asr.jsonl" \
  --cache "$R/pretrained/whisper_medium" --adapter "${ASR_ADAPTER:?Set ASR_ADAPTER to your local training output}"
"$PY" "$A/run_piper_tts_cdsd.py" --asr "$OUT/asr.jsonl" --out "$OUT/recon" \
  --model "$R/pretrained/piper_zh/zh_CN-chaowen-medium.onnx" --metadata "$OUT/metadata.jsonl"
"$PY" "$E/score_wenet_cer.py" --experiment_root "$E" --metadata "$OUT/metadata.jsonl" --out "$OUT/cer.json"
```

For zero-shot ASR, omit `--adapter` and set a new output directory. For training, use `train_whisper_lora_cdsd.py` with `--train_manifest`, `--output_dir` and `--download_root`.

See [runtime configuration](../../docs/RELOCATION.md) and [Mandarin ASR setup](../../environments/README.md#wenet-for-mandarin).

## Manual LOSO fold

Training (define `FOLD` and allocate GPUs before launch):
```bash
PKG="$PWD/.runtime/CP-DSR/baselines/ASR-TTS"
PHASE=train bash "$PKG/LOSO/run_fold.sh" "$FOLD" "$GPU"
```

Evaluation:
```bash
PHASE=eval bash "$PKG/LOSO/run_fold.sh" "$FOLD" "$GPU"
```

## CDSD adaptation

Run each command separately from the configured release root.

ASR training:
```bash
A="$PWD/.runtime/CP-DSR/baselines/ASR-TTS/CDSD"
PHASE=train bash "$A/run_finetuned.sh"
```

Development synthesis and scoring:
```bash
PHASE=eval bash "$A/run_finetuned.sh"
```
