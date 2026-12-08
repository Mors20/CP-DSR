# TORGO LOSO

The fold identifiers are F01, M01, M02 and M04.

## Methods

- [CosyVoice](../../methods/cosyvoice/README.md)
- [Qwen-TTS](../../methods/qwen_tts/README.md)
- [GPT-SoVITS](../../methods/gpt_sovits/README.md)
- [VALL-E](../../methods/valle/README.md)
- [ASR-TTS](../../methods/asr_tts/README.md)
- [Unit-based DSR](../../methods/unit_based/README.md)
- [Flow-Matching DSR](../../methods/flow_matching/README.md)

## Fold inputs

Each fold uses `manifests/protocols.v1/torgo_loso/<fold>/{train,dev,test}.jsonl`. The test speaker uses headMic recordings. Development speakers for F01, M01, M02 and M04 are M01, M02, M04 and F01 respectively. All other speakers belong to training.

## Independent backbone training

For the all-microphone Qwen-TTS, GPT-SoVITS and VALL-E routes, use one task per invocation. Set `MODEL` to `qwen_tts`, `gpt_sovits` or `valle`.

Stage 2:
```bash
P="$PWD/.runtime/CP-DSR"
JOB="$P/backbones/common/TORGO_LOSO_ALLMIC_NODEV/job.py"
python "$JOB" --project "$P" --fold "$FOLD" --backbone "$MODEL" --task stage2
```

Stage 3:
```bash
python "$JOB" --project "$P" --fold "$FOLD" --backbone "$MODEL" --task stage3 --stage2-checkpoint "$STAGE2"
```
