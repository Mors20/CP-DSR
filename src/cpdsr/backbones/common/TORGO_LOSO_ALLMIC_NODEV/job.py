"""One isolated LOSO backbone task. Uses explicitly supplied model paths."""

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
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from prepare import FOLDS, atomic_json, digest, read_rows

PACKAGES = {"qwen_tts": "Qwen-TTS", "gpt_sovits": "gpt_sovits_ctc", "valle": "VALL-E"}


def flags(**values):
    result = []
    for key, value in values.items():
        if value is None or value is False:
            continue
        result.append("--" + key)
        if value is not True:
            result.append(str(value))
    return result


class Job:
    def __init__(self, project, fold, backbone, task, checkpoint=None, stage=None, split="test", seed=12000, stage2_checkpoint=None):
        self.checkpoint = Path(checkpoint).resolve() if checkpoint else None
        self.stage, self.split, self.seed = stage, split, seed
        self.stage2_checkpoint = Path(stage2_checkpoint).resolve() if stage2_checkpoint else None
        self.p = Path(project).resolve()
        self.root = self.p.parent
        self.fold, self.backbone, self.task = fold, backbone, task
        self.code = self.p / "backbones/common/TORGO_LOSO_ALLMIC_NODEV"
        self.package = self.p / "backbones" / PACKAGES.get(backbone, "gpt_sovits_ctc")
        self.data = self.p / "datasets/TORGO/loso/severe_allmic_nodev" / fold / "phoneme"
        self.ckroot = self.p / "checkpoints/torgo/loso" / fold
        self.output = self.ckroot / ("stage1_phoneme" if backbone == "phoneme" else backbone)
        self.logs = self.code / "logs" / fold / backbone
        self.result = self.package / "LOSO_ALLMIC_NODEV/results" / fold
        self.logs.mkdir(parents=True, exist_ok=True)
        self.output.mkdir(parents=True, exist_ok=True)
        self.py = self.root / "conda_envs" / ("qwen3tts" if backbone == "qwen_tts" else "seedvc") / "bin/python"
        self.scorer_py = self.root / "conda_envs/seedvc/bin/python"
        self.frontend = self.ckroot / ("stage1_text" if backbone == "qwen_tts" else "stage1_phoneme")
        self.cache = self.package / "LOSO_ALLMIC_NODEV/cache" / fold
        self.shared = self.package / "shared"
        common = self.p / "backbones/common/cpdsr_conditioning"
        if common.is_dir():
            self.shared = common
        self.qwen_model = self.root / "pretrained_models/Qwen3-TTS-12Hz-0.6B-Base"
        self.gpt = self.root / "GPT-SoVITS"
        self.gpt_ckpt = self.gpt / "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/t2s.ckpt"
        self.sovits_ckpt = self.gpt / "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/sovits.pth"
        self.hubert = self.gpt / "GPT_SoVITS/pretrained_models/chinese-hubert-base"
        self.pretrained = self.p / "checkpoints/pretrained/amphion_valle_v2"
        if not self.pretrained.exists():
            self.pretrained = self.package / "checkpoints/pretrained/Amphion_VALLE_V2"
        self.reward = self.root / "hf_cache/xdg/whisper"
        self.fixed = self.data / "fixed_reference.jsonl"
        self.prompt = read_rows(self.fixed)[0]["tgt"]
        self.audit = _cpdsr_json_loads((self.data / "audit.json").read_text())
        self.env = dict(os.environ)
        self.env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                        OPENBLAS_NUM_THREADS="4", NUMBA_NUM_THREADS="4",
                        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TRANSFORMERS_NO_TF="1", USE_TF="0",
                        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        self.env["PYTHONPATH"] = os.pathsep.join(map(str, [self.package / "src", self.shared / "core",
            self.shared / "stage2_prefix", self.package / "third_party/Amphion",
            self.package / "third_party/qwen3_tts"]))
        self.env["HF_HOME"] = str(self.root / ("hf_cache_qwen3tts" if backbone == "qwen_tts" else "hf_cache"))
        self.env["HF_HUB_CACHE"] = str(Path(self.env["HF_HOME"]) / "hub")
        self.env["HUGGINGFACE_HUB_CACHE"] = self.env["HF_HUB_CACHE"]
        self.env.pop("TRANSFORMERS_CACHE", None)

    def run(self, command, label):
        command = list(map(str, command))
        log = self.logs / (label + ".log")
        with (self.logs / "commands.jsonl").open("a") as record:
            record.write(json.dumps({"time": time.time(), "gpu": self.env.get("CUDA_VISIBLE_DEVICES"),
                                     "command": command, "log": str(log)}) + "\n")
        print(f"[{self.fold}/{self.backbone}] {label}: {shlex.join(command)}", flush=True)
        with log.open("a", buffering=1) as out:
            out.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S%z')} {shlex.join(command)} ===\n")
            subprocess.run(command, env=self.env, cwd=self.package, stdout=out, stderr=subprocess.STDOUT, check=True)

    def provenance(self, stage):
        return {"fold": self.fold, "test_speaker": self.fold, "backbone": self.backbone, "stage": stage,
                "manifest_md5": self.audit["output_md5"], "canonical_manifest_md5": self.audit["input_md5"],
                "frontend": str(self.frontend), "fixed_reference": read_rows(self.fixed)[0],
                "protocol": "allmic_train_libritts_headmic_test_nodev"}

    def stage2_command(self, smoke=False):
        out = self.output / ("smoke_stage2" if smoke else "stage2")
        train = self.data / "train_stage2.jsonl"
        dev = self.data / "train_monitor64.jsonl"
        if self.backbone == "qwen_tts":
            values = {"model": self.qwen_model, "ctc-checkpoint": self.frontend, "train-manifest": train,
                "val-manifest": dev, "prompt-wav": self.prompt, "cache-dir": self.cache / "stage2",
                "output-dir": out, "steps": 2 if smoke else 0, "batch-size": 1,
                "grad-accum": 1 if smoke else 16, "learning-rate": 2e-4, "lora-r": 2,
                "lora-alpha": 8, "lora-dropout": 0, "x-vector-only": True, "audio-learning-rate": 2e-4,
                "gen-ctc-learning-rate": 1e-3, "gen-ctc-weight": 0.3, "gen-ctc-ramp-steps": 1000,
                "warmup-steps": 1000, "save-every": 1 if smoke else 250,
                "milestone-every": 1 if smoke else 1000, "log-every": 1 if smoke else 10,
                "val-every": 2 if smoke else 500, "val-samples": 4 if smoke else 8}
            if (out / "last.pt").exists():
                values["resume"] = out / "last.pt"
            return [self.py, self.package / "src/train_stage2.py", *flags(**values)]
        if self.backbone == "gpt_sovits":
            return [self.py, self.package / "src/train_gpt_sovits_ctc_ar.py", *flags(
                cpdsr_root=self.shared, gpt_sovits=self.gpt, gpt_ckpt=self.gpt_ckpt,
                sovits_ckpt=self.sovits_ckpt, hubert=self.hubert, frontend_ckpt=self.frontend,
                train_manifest=train, val_manifest=dev, semantic_cache=self.cache / "semantic",
                out=out, t2s_tuning="full", prompt_mode="none", steps=0, warmup=1000,
                grad_accum=8, lr_audio=2e-4, lr_t2s=2e-5, lr_gctc=1e-3,
                gen_ctc_weight=0.3, gen_ctc_ramp_steps=1000, log_every=25, eval_every=250,
                save_every=1000, val_rows=100, seed=0, resume=True, smoke=smoke)]
        return [self.py, self.package / "src/train_valle_ctc_stage2.py", *flags(
            **self.valle_assets(), frontend_ckpt=self.frontend, train_manifest=train, val_manifest=dev,
            token_cache=self.cache / "speech", out=out, steps=0, grad_accum=8, warmup=1000,
            lr_audio=2e-4, lr_full_ar=1e-5, lr_ctc=1e-3, gen_ctc_weight=0.3,
            eval_every=500, val_rows=32, save_every=2500, seed=0, resume=True,
            ar_only=True, full_ar=True, no_ar_prompt=True, compressor_mode="legacy", pblank_threshold=.95, smoke=smoke)]

    def valle_assets(self):
        return dict(cpdsr_root=self.shared, amphion_root=self.package / "third_party/Amphion",
                    ar_ckpt=self.pretrained / "valle_ar.bin",
                    nar_ckpt=self.pretrained / "valle_nar.bin",
                    codec_dir=self.pretrained / "speechtokenizer_hubert_avg")

    def stage3_command(self, smoke=False):
        out = self.output / ("smoke_stage3" if smoke else "stage3")
        parent = self.stage2_checkpoint
        if parent is None:
            raise ValueError("stage3 requires --stage2-checkpoint")
        train = self.data / "train_stage3.jsonl"
        if self.backbone == "qwen_tts":
            return [self.py, self.package / "src/train_stage3_grpo.py", *flags(**{
                "model": self.qwen_model, "stage2-checkpoint": parent, "ctc-checkpoint": self.frontend,
                "train-manifest": train, "eval-manifest": self.data / "train_monitor100.jsonl",
                "prompt-wav": self.prompt, "cache-dir": self.cache / "stage3", "output-dir": out,
                "whisper-model": "small", "whisper-root": self.reward, "group-size": 4, "utts-per-step": 4,
                "steps": 0, "learning-rate": 1e-6, "temperature": .8, "top-k": 25, "top-p": .95,
                "max-new-tokens": 200, "max-ref-words": 4, "save-every": 250, "log-every": 5,
                "eval-every": 0, "smoke": smoke})]
        if self.backbone == "gpt_sovits":
            return [self.py, self.package / "src/train_stage3_grpo.py", *flags(**{
                "cpdsr-root": self.shared, "gpt-sovits": self.gpt, "gpt-ckpt": self.gpt_ckpt,
                "sovits-ckpt": self.sovits_ckpt, "frontend-ckpt": self.frontend, "stage2-checkpoint": parent,
                "manifest": train, "output": out, "whisper-cache": self.reward,
                "fixed-reference-manifest": self.fixed, "reward-model": "small", "steps": 0,
                "group-size": 4, "utts-per-step": 4, "max-ref-words": 4, "learning-rate": 1e-6,
                "temperature": .8, "top-k": 25, "top-p": .95, "min-tokens": 5, "max-tokens": 240,
                "save-every": 250, "seed": 0, "resume": True, "smoke": smoke})]
        return [self.py, self.package / "src/train_stage3_grpo.py", *flags(
            **self.valle_assets(), manifest=train, frontend_ckpt=self.frontend, stage2_ckpt=parent,
            token_cache=self.cache / "speech", whisper_cache=self.reward, fixed_reference_manifest=self.fixed,
            out=out, steps=0, resume=True, group_size=4, utts_per_step=4, temperature=.8,
            top_k=25, top_p=.95, min_tokens=5, max_tokens=240, max_ref_words=4, lr=1e-6,
            reward_asr="small", save_every=250, log_every=5, smoke=smoke)]

    def evaluate(self, stage, checkpoint, split, seed=12000):
        if stage == "stage3" and self.stage2_checkpoint is None:
            raise ValueError("Stage-3 evaluation requires --stage2-checkpoint")
        manifest = self.data / (split + ".jsonl")
        count = len(read_rows(manifest))
        out = self.result / stage / split / checkpoint.stem / ("seed_" + str(seed))
        metric = out / "whisper_medium_wer.json"
        if metric.exists():
            result = _cpdsr_json_loads(metric.read_text())
            assert result["summary"]["ALL"]["n"] == count
            return float(result["summary"]["ALL"]["wer"]), metric
        out.mkdir(parents=True, exist_ok=True)
        if self.backbone == "qwen_tts":
            command = [self.py, self.package / "src/eval_stage2.py", *flags(**{
                "model": self.qwen_model, "checkpoint": checkpoint, "ctc-checkpoint": self.frontend,
                "manifest": manifest, "prompt-wav": self.prompt, "cache-dir": self.cache / ("eval_" + split),
                "output-dir": out, "limit": count, "seed": seed})]
            metadata = out / "metadata_step_qwen.jsonl"
        elif self.backbone == "gpt_sovits":
            command = [self.py, self.package / "src/evaluate_gpt_sovits_ctc_ar.py", *flags(
                cpdsr_root=self.shared, gpt_sovits=self.gpt, gpt_ckpt=self.gpt_ckpt,
                sovits_ckpt=self.sovits_ckpt, hubert=self.hubert, frontend_ckpt=self.frontend,
                checkpoint=checkpoint if stage == "stage2" else self.stage2_checkpoint,
                stage3_checkpoint=checkpoint if stage == "stage3" else None,
                prompt_manifest=self.fixed, fixed_reference_manifest=self.fixed, test_manifest=manifest,
                semantic_cache=self.cache / ("eval_" + split), out=out, limit=count,
                decoder_phone_mode="ctc_predicted", acoustic_reference="prompt", semantic_source="predicted",
                ar_decode="greedy", seed=seed)]
            metadata = out / "metadata.jsonl"
        else:
            command = [self.py, self.package / ("src/generate.py" if stage == "stage2" else "src/generate_stage3.py"),
                *flags(**self.valle_assets(), train_manifest=self.fixed, fixed_reference_manifest=self.fixed,
                test_manifest=manifest, frontend_ckpt=self.frontend,
                stage2_ckpt=checkpoint if stage == "stage2" else self.stage2_checkpoint,
                stage3_ckpt=checkpoint if stage == "stage3" else None,
                token_cache=self.cache / ("eval_" + split), out=out, samples=count,
                max_new_tokens=800, temperature=0, nar_condition_mode="empty", seed=seed)]
            metadata = out / "metadata.jsonl"
        label = f"{stage}_{split}_{checkpoint.stem}_{seed}"
        self.run(command, label + "_generate")
        rows = read_rows(metadata)
        assert len(rows) == count and len({r["tag"] for r in rows}) == count
        assert all(Path(r["wav"]).is_file() for r in rows)
        source_rows = read_rows(manifest)
        assert {r.get("src", r.get("source")) for r in rows} == {r["src"] for r in source_rows}
        self.run([self.scorer_py, self.p / "backbones/VALL-E/src/score_whisper.py", *flags(
            metadata=metadata, output=metric, download_root=self.reward, model="medium")], label + "_score")
        result = _cpdsr_json_loads(metric.read_text())
        assert result["summary"]["ALL"]["n"] == count
        atomic_json(out / "COMPLETE.json", {"n": count, "missing": 0, "seed": seed,
                    "checkpoint": str(checkpoint), "checkpoint_md5": digest(checkpoint), **self.provenance(stage)})
        return float(result["summary"]["ALL"]["wer"]), metric

    def checkpoint_step(self, path):
        command = [str(self.scorer_py), "-c", "import torch,sys;print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['step'])", str(path)]
        return int(subprocess.check_output(command, env=self.env, text=True).strip())

    def execute(self):
        assert self.audit["fold"] == self.fold
        for name, expected in self.audit["output_md5"].items():
            assert digest(self.data / (name + ".jsonl")) == expected
        if self.backbone == "phoneme":
            script = self.p / "backbones/gpt_sovits_ctc/stage1/train_stage1_wavlm_phoneme_ctc.py"
            common = flags(train_manifest=self.data / "train_stage1.jsonl", val_manifest=self.data / "dev.jsonl",
                phone_vocab=self.root / "Amphion/models/tts/maskgct/g2p/g2p/vocab.json",
                bs=8, accum=2, lr=3e-5, max_steps=0, warmup=1000, eval_steps=1000,
                workers=4, resume=True, save_optimizer=True)
            smoke = self.output / "smoke"
            if not (smoke / "PASSED.json").exists():
                self.run([self.py, script, *common, "--out", smoke, "--smoke"], "smoke")
                atomic_json(smoke / "PASSED.json", {"time": time.time()})
            atomic_json(self.output / "loso_metadata.json", self.provenance("stage1"))
            self.run([self.py, script, *common, "--out", self.output], "train")
            status = _cpdsr_json_loads((self.output / "STAGE1_COMPLETE.json").read_text())
            return
        if self.task in ("stage2", "stage3"):
            stage = self.task
            if self.backbone != "qwen_tts":
                assert any((self.frontend / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))
            smoke = self.output / ("smoke_" + stage)
            command = self.stage2_command if stage == "stage2" else self.stage3_command
            if not (smoke / "PASSED.json").exists():
                self.run(command(smoke=True), stage + "_smoke")
                atomic_json(smoke / "PASSED.json", {"time": time.time()})
            atomic_json(self.output / stage / "loso_metadata.json", self.provenance(stage))
            self.run(command(), stage + "_train")
        elif self.task == "evaluate":
            if self.checkpoint is None or self.stage is None:
                raise ValueError("evaluate requires --checkpoint and --stage")
            wer, metric = self.evaluate(self.stage, self.checkpoint, self.split, self.seed)
            print(json.dumps({"wer": wer, "metrics": str(metric)}))
        else:
            raise ValueError(self.task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--fold", choices=FOLDS, required=True)
    ap.add_argument("--backbone", choices=[*PACKAGES, "phoneme"], required=True)
    ap.add_argument("--task", choices=["stage1", "stage2", "stage3", "evaluate"], required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--stage2-checkpoint")
    ap.add_argument("--stage", choices=["stage2", "stage3"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--seed", type=int, default=12000)
    ap.add_argument("--dry-run", action="store_true")
    args = _cpdsr_argument_resolver(ap.parse_args(), anchor=__file__)
    job = Job(args.project, args.fold, args.backbone, args.task, args.checkpoint, args.stage, args.split, args.seed, args.stage2_checkpoint)
    if args.dry_run:
        for name in ("stage2", "stage3"):
            command = job.stage2_command() if name == "stage2" else job.stage3_command()
            print(shlex.join(map(str, command)))
        return
    job.execute()
    atomic_json(job.code / "state" / args.fold / args.backbone / (args.task + ".DONE.json"),
                {"time": time.time(), "pid": os.getpid(), **job.provenance(args.task)})


if __name__ == "__main__":
    main()
