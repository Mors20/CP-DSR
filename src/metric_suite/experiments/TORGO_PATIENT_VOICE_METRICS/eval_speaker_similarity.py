#!/usr/bin/env python3

from pathlib import Path as _CPDSRPath
import sys as _cpdsr_sys
for _cpdsr_parent in _CPDSRPath(__file__).resolve().parents:
    if (_cpdsr_parent / "config/assets.json").is_file():
        _cpdsr_sys.path.insert(0, str(_cpdsr_parent / "scripts"))
        break
else:
    raise RuntimeError("Cannot locate CP-DSR release root")
from release_paths import bindings as _cpdsr_bindings, resolve_arguments as _cpdsr_argument_resolver
_cpdsr_path, _cpdsr_json_load, _cpdsr_json_loads, _cpdsr_checkpoint_load = _cpdsr_bindings(__file__)

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


def load_audio(path, device):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(0, keepdim=True)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav, sr, 16000)
    return wav.to(device)


def main():
    parser = argparse.ArgumentParser(description="F5-TTS official WavLM-large + ECAPA speaker similarity.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--f5-src", required=True, help="Directory containing the f5_tts package")
    parser.add_argument("--s3prl-src", required=True)
    parser.add_argument("--wavlm-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = _cpdsr_argument_resolver(parser.parse_args(), anchor=__file__)
    rows = [_cpdsr_json_loads(x) for x in open(args.metadata, encoding="utf-8") if x.strip()]
    self_comparison = all(Path(row["wav"]).resolve() == Path(row["src"]).resolve() for row in rows)
    model = None
    if not self_comparison:
        sys.path.insert(0, args.s3prl_src)
        from s3prl.upstream.wavlm.hubconf import wavlm_local
        original_hub_load = torch.hub.load

        def local_hub_load(repo_or_dir, model_name, *hub_args, **hub_kwargs):
            if model_name == "wavlm_large":
                return wavlm_local(args.wavlm_checkpoint)
            return original_hub_load(repo_or_dir, model_name, *hub_args, **hub_kwargs)

        torch.hub.load = local_hub_load
        sys.path.insert(0, args.f5_src)
        from f5_tts.eval.ecapa_tdnn import ECAPA_TDNN_SMALL
        model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
        state = _cpdsr_checkpoint_load(args.checkpoint, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"], strict=False)
        model = model.to(args.device).eval()
    scores = []
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f, torch.inference_mode():
        for position, row in enumerate(rows, 1):
            if self_comparison:
                score = 1.0
            else:
                generated = model(load_audio(row["wav"], args.device))
                source = model(load_audio(row["src"], args.device))
                score = float(F.cosine_similarity(generated, source)[0].item())
            scores.append(score)
            f.write(json.dumps({"index": row["index"], "tag": row["tag"], "speaker_similarity": score}) + "\n")
            if position % 10 == 0:
                f.flush()
                print(f"processed={position}/{len(rows)}", flush=True)
    if len(scores) != 361:
        raise RuntimeError(f"Expected 361 scores, got {len(scores)}")
    print(json.dumps({"count": len(scores), "speaker_similarity": float(np.mean(scores))}, indent=2))


if __name__ == "__main__":
    main()
