"""Run a Trainer with periodic resumable saves until interrupted."""
import json
import os
import random
from pathlib import Path


def _portable_rng_save(trainer):
    import numpy as np
    import torch

    def save(directory):
        algorithm, keys, pos, has_gauss, cached = np.random.get_state()
        state = {"numpy": (algorithm, keys.tolist(), pos, has_gauss, cached),
                 "python": random.getstate(), "cpu": torch.random.get_rng_state()}
        if torch.cuda.is_available():
            from transformers.training_args import ParallelMode
            state["cuda"] = (torch.cuda.get_rng_state_all() if
                             trainer.args.parallel_mode == ParallelMode.DISTRIBUTED
                             else torch.cuda.get_rng_state())
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        name = ("rng_state.pth" if trainer.args.world_size == 1 else
                f"rng_state_{trainer.args.process_index}.pth")
        tmp = directory / (name + ".part")
        torch.save(state, tmp)
        os.replace(tmp, directory / name)
    return save


def train_continuously(trainer, resume, export_metadata):
    from transformers import TrainerCallback

    class PublishFrontend(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                root = Path(args.output_dir)
                folder = root / f"checkpoint-{state.global_step}"
                if not (folder / "config.json").is_file() or not any(folder.glob("*.safetensors")) and not any(folder.glob("pytorch_model*.bin")):
                    raise RuntimeError(f"No saved frontend in {folder}")
                export_metadata(str(folder))
                tmp = root / ".frontend-current.tmp"
                tmp.unlink(missing_ok=True)
                tmp.symlink_to(folder.name, target_is_directory=True)
                os.replace(tmp, root / "frontend-current")
            return control

    trainer.add_callback(PublishFrontend())
    if trainer.args.max_steps > 0:
        return trainer.train(resume_from_checkpoint=resume)
    if trainer.args.max_steps != 0:
        raise ValueError("Use 0 for continuous training")
    interval = int(trainer.args.save_steps)
    if interval < 1:
        raise ValueError("Continuous training requires a positive save interval")
    current = 0
    if resume:
        current = json.loads((Path(resume) / "trainer_state.json").read_text())["global_step"]
    trainer.args.save_only_model = False
    trainer.args.lr_scheduler_type = "constant_with_warmup"
    trainer._save_rng_state = _portable_rng_save(trainer)
    while True:
        boundary = (current // interval + 1) * interval
        trainer.args.max_steps = boundary
        trainer.train(resume_from_checkpoint=resume)
        current = trainer.state.global_step
        if current != boundary:
            raise RuntimeError(f"Training exited at {current}; expected {boundary}")
        resume = str(Path(trainer.args.output_dir) / f"checkpoint-{current}")
        trainer.accelerator.wait_for_everyone()
        if not (Path(resume) / "trainer_state.json").is_file():
            raise FileNotFoundError(resume)
