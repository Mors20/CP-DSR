"""CPU-only path/CLI checks. GPU smokes run after allocation, never on busy GPUs."""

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
import ast
import json
from pathlib import Path

from job import Job
from prepare import FOLDS, atomic_json


def declared_options(script):
    result = set()
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            result.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--"))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    report = []
    for fold in FOLDS:
        for backbone in ("qwen_tts", "gpt_sovits", "valle"):
            job = Job(args.project, fold, backbone, "stage2")
            for stage in ("stage2", "stage3"):
                command = job.stage2_command() if stage == "stage2" else job.stage3_command()
                py, script, *tokens = map(str, command)
                assert Path(py).is_file()
                options = declared_options(Path(script))
                unknown = {t for t in tokens if t.startswith("--")} - options
                assert not unknown, (script, unknown)
                assert not any("pairs_val_torgo_path" in t or "/severe/" in t for t in tokens)
                assert str(job.data) in " ".join(tokens)
                report.append({"fold": fold, "backbone": backbone, "stage": stage, "command": command})
            assets = [job.qwen_model] if backbone == "qwen_tts" else [job.gpt_ckpt, job.sovits_ckpt, job.hubert] if backbone == "gpt_sovits" else [
                job.pretrained / "valle_ar.bin", job.pretrained / "valle_nar.bin",
                job.pretrained / "speechtokenizer_hubert_avg/SpeechTokenizer.pt"]
            assert all(asset.exists() for asset in assets), assets
            assert (job.reward / "small.pt").is_file()
            assert (job.reward / "medium.pt").is_file()
            if backbone == "qwen_tts":
                cfg = _cpdsr_json_loads((job.frontend / "config.json").read_text())
                vocab = _cpdsr_json_loads((job.frontend / "vocab.json").read_text())
                assert set("abcdefghijklmnopqrstuvwxyz").issubset(vocab)
                assert cfg["vocab_size"] >= max(vocab.values()) + 1
                assert cfg["pad_token_id"] == vocab["[PAD]"]
                assert cfg["hidden_size"] == 1024
    serializable = [{**r, "command": list(map(str, r["command"]))} for r in report]
    atomic_json(args.project / "backbones/common/TORGO_LOSO_ALLMIC_NODEV/state/preflight.json",
                {"status": "passed", "checks": serializable, "gpu_smoke": "deferred until GPU allocation"})
    print(f"PASS: {len(report)} fold/stage command contracts, model assets, reward and test exclusion")


if __name__ == "__main__":
    main()
