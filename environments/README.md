# Environment profiles

| Profile | Components | Python | Torch | Transformers |
|---|---|---|---|---|
| seedvc | CosyVoice, GPT-SoVITS, VALL-E, Flow | 3.10.20 | 2.1.0+cu121 | 4.44.2 |
| qwen3tts | Qwen-TTS | 3.10.20 | 2.5.1+cu121 | 4.57.3 |
| unit_based | Unit-based DSR | 3.10.20 | 2.1.0+cu121 | 4.44.2 |
| jasper | Jasper | 3.10.20 | 2.1.2+cpu | 4.39.3 |

Package versions are listed in each profile's `requirements-observed.txt`.
Create separate environments and supply their paths through `python_envs` in
the runtime configuration.

Unit-based DSR uses its dedicated virtual environment, not the seedvc package
list. In particular it requires `vector-quantize-pytorch==1.27.20` for the
configured quantizer arguments; version 1.14.2 cannot instantiate this model.
Use the Unit profile's requirements and `scripts/setup_environment.sh` in its
implementation directory. Set `PYTHON_BIN` for its shell launchers when using
a relocated environment.

Qwen-TTS requires Transformers 4.57.3 and compatible Tokenizers 0.22.x. An older environment
can pass an argument-parser check but fail when the model module is imported.
Install these versions in the dedicated Qwen environment, not the CosyVoice
environment. For compatibility testing on an existing shared machine, an
isolated package overlay can be used without changing the shared environment:

```bash
/path/to/qwen3tts/bin/python -m pip install --no-deps \
  --target "$PWD/.runtime-deps/qwen" transformers==4.57.3 tokenizers==0.22.1 \
  numpy==1.26.4 sox==1.5.0 onnxruntime==1.23.2 einops==0.8.2 \
  coloredlogs==15.0.1 humanfriendly==10.0 flatbuffers==25.9.23
export PYTHONPATH="$PWD/.runtime-deps/qwen${PYTHONPATH:+:$PYTHONPATH}"
```

Do not export the Qwen overlay into a CosyVoice/GPT-SoVITS/VALL-E process.
The overlay command supplies compatibility packages on top of an existing Torch
environment; it is not a replacement for the full profile dependencies. Install
the system `sox` executable as well when using transforms that invoke SoX.

## WeNet for Mandarin

Create the worker environment using the seedvc interpreter so that it shares the Torch installation. Set `python_envs.wenet` in the runtime configuration to this environment. Run from the release root and adjust the two environment paths to your installation.

```bash
SEEDVC="../envs/seedvc"
WENET="../envs/wenet"
"$SEEDVC/bin/python" -m venv --system-site-packages "$WENET"
"$WENET/bin/python" -m pip install 'git+https://github.com/wenet-e2e/wenet.git@a54b90bc768679bd4217e4c7765c0671fbfb3a7a'
```

After runtime configuration, verify the worker loads your local WenetSpeech Conformer:

```bash
E="$PWD/.runtime/CP-DSR/experiments/CDSD_CosyVoice"
HOME="$E/wenet_home" .runtime/conda_envs/wenet/bin/python "$E/wenet_asr_worker.py" </dev/null
```

The worker prints a JSON ready message. The acoustic weights, recognition config and vocabulary are under `pretrained/wenetspeech/`.
