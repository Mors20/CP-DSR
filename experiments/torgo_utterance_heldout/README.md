# TORGO utterance-held-out

## Methods

- [CosyVoice](../../methods/cosyvoice/README.md)
- [Qwen-TTS](../../methods/qwen_tts/README.md)
- [GPT-SoVITS](../../methods/gpt_sovits/README.md)
- [VALL-E](../../methods/valle/README.md)
- [ASR-TTS](../../methods/asr_tts/README.md)
- [Unit-based DSR](../../methods/unit_based/README.md)
- [Flow-Matching DSR](../../methods/flow_matching/README.md)

## Data and execution

Use `manifests/protocols.v1/torgo_utterance/{train,dev,test}.jsonl`. Repeated normalized prompts stay in one partition across microphones, speakers and auxiliary speech. The test list contains 361 recordings. Corpus-only training uses `train_corpus.jsonl`.

Map the `src` and `tgt` audio roots in the runtime configuration. CosyVoice and Qwen-TTS use `stage1_text/`. GPT-SoVITS and VALL-E use `stage1_phoneme/`. For CosyVoice, run the [training and inference commands](../../methods/cosyvoice/README.md). For ASR-TTS, use the [held-out recipe](../../methods/asr_tts/README.md#torgo-utterance-held-out).
