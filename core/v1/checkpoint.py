from datetime import datetime
import os
import random
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
from torch.nn import Module
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer

from core.v1.distributed import barrier, is_main_process
from core.v1.scheduler import WarmupCosineScheduler


def get_latest_checkpoint(checkpoint_root: str | Path) -> Path | None:
    checkpoint_root = Path(checkpoint_root)
    dirs = sorted([x for x in checkpoint_root.iterdir() if x.is_dir()], key=lambda x: x.name)
    if dirs:
        return dirs[-1]
    return None


def get_checkpoint_path(checkpoint_root: str | Path) -> Path:
    checkpoint_root = Path(checkpoint_root)
    folder_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return checkpoint_root / folder_name


def unwrap_model(model) -> Module:
    if isinstance(model, DDP):
        return model.module
    return model


def get_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state()

    return state


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(
    checkpoint_root: str | Path,
    model: Module,
    optimizer: Optimizer,
    scheduler: WarmupCosineScheduler,
    train_config,
    step: int,
    tokens_seen,
    epoch: int,
    batch_in_epoch,
    rank: int,
):
    checkpoint_dir = Path(checkpoint_root) / f"step_{step:08d}"

    if is_main_process():
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        state = {
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "train_config": asdict(train_config),
            "step": step,
            "tokens_seen": tokens_seen,
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
        }

        tmp_path = checkpoint_dir / "training_state.tmp"
        final_path = checkpoint_dir / "training_state.pt"

        torch.save(state, tmp_path)
        os.replace(tmp_path, final_path)

    barrier()
    torch.save(get_rng_state(), checkpoint_dir / f"rng_rank_{rank}.pt")
    barrier()


def load_checkpoint(
    checkpoint_dir: str | Path,
    model: Module,
    optimizer: Optimizer,
    scheduler: WarmupCosineScheduler,
    rank: int,
):
    checkpoint_path = get_latest_checkpoint(checkpoint_dir)
    if checkpoint_path is None:
        raise RuntimeError(f"Can't resum training for checkpoint {checkpoint_dir}")

    state = torch.load(
        checkpoint_path / "training_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    unwrap_model(model).load_state_dict(state["model"])

    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])

    rng_state = torch.load(
        checkpoint_path / f"rng_rank_{rank}.pt",
        map_location="cpu",
        weights_only=False,
    )
    set_rng_state(rng_state)

    return {
        "step": state["step"],
        "tokens_seen": state["tokens_seen"],
        "epoch": state["epoch"],
        "batch_in_epoch": state["batch_in_epoch"],
    }
