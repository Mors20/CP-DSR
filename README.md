# Beyond Hard Transcripts: A Continuous Interface to Pre-trained TTS for Dysarthric Speech Reconstruction



[Project page and listening samples](https://mors20.github.io/CP-DSR/) · [Method](#method) · [Experiments](#experiments) · [Getting started](#getting-started)

**CP-DSR** (Continuous-Prefix Dysarthric Speech Reconstruction) reconstructs dysarthric speech without feeding a hard transcript to the synthesizer. CTC labels tell the system **which frames to pool**; the pooled encoder features, not the labels, tell the generator **what to say**. A speech adaptor projects those features into a continuous prefix for a pre-trained TTS backbone.

## Method

```mermaid
flowchart LR
    A["Dysarthric speech"] --> B["Speech encoder"]
    B --> C["CTC-guided pooling"]
    C --> D["Speech adaptor"]
    D -->|"Continuous prefix"| E["Pre-trained TTS backbone"]
    E --> F["Reconstructed speech"]
```

| Dimension | How CP-DSR handles it |
| --- | --- |
| **Pronunciation: restore** | Retain continuous encoder features that can carry acoustic evidence beyond the predicted CTC labels. |
| **Duration: normalize** | Discard blank-aligned frames and average each contiguous run of the same non-blank label into one vector, regardless of its frame count. |
| **Prosody: regenerate** | Let the pre-trained generator assign output timing, rhythm, and intonation through its native synthesis pipeline. |

Training proceeds in three stages: **CTC frontend training**, **supervised generator adaptation** with an auxiliary generation-side CTC loss, and **GRPO refinement** with an ASR-based content reward.

## Experiments

| Setting | Protocol | Metric |
| --- | --- | --- |
| [TORGO utterance-held-out](experiments/torgo_utterance_heldout/README.md) | Hold out utterances by normalized transcript | WER |
| [TORGO leave-one-speaker-out](experiments/torgo_loso/README.md) | Hold out F01, M01, M02, and M04 in turn | WER |
| [UASpeech](experiments/uaspeech/README.md) | Isolated words; B1/B3 for training and B2 for testing | WER, exact-match word scoring |
| [CDSD Part B](experiments/cdsd/README.md) | Mandarin; speaker-dependent 8:1:1 protocol | CER |

### Implementations

- **TTS backbones:** [CosyVoice2](methods/cosyvoice/README.md), [Qwen3-TTS](methods/qwen_tts/README.md), [GPT-SoVITS](methods/gpt_sovits/README.md), and [VALL-E](methods/valle/README.md).
- **Baselines:** [ASR–TTS](methods/asr_tts/README.md), [Unit-based DSR](methods/unit_based/README.md), and [Flow-Matching DSR](methods/flow_matching/README.md).

## Getting started

1. Set up the [Python environment](environments/README.md) for your method.
2. Point the [local runtime configuration](docs/RELOCATION.md) at your audio directories and Python environments.
3. Follow an [experiment guide](#experiments) for data preparation, training, inference, and scoring.

The shared train, dev, and test manifests are under [`manifests/protocols.v1/`](manifests/protocols.v1/). The repository includes manifests and synthetic voice-conditioning references, not corpus audio.

Run each training stage separately. For a newly trained CTC frontend, wait for a periodic save to publish `<stage1-output>/frontend-current` before stopping Stage 1, then pass that directory to Stage 2.
