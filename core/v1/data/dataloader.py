from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from core.v1.data.dataset import PackedTokenDataset
from utils.logging import log_info


def build_dataloaders(
    data_dir: str | Path,
    seq_len: int,
    micro_batch_size: int,
    rank: int = 0,
    world_size: int = 1,
    num_workers: int = 4,
    seed: int = 42,
):
    data_dir = Path(data_dir)

    train_dataset = PackedTokenDataset(
        path=data_dir / "train.bin",
        seq_len=seq_len,
    )

    val_dataset = PackedTokenDataset(
        path=data_dir / "val.bin",
        seq_len=seq_len,
    )

    log_info(train_dataset)

    if rank == 0:
        log_info(val_dataset)

    if world_size > 1:

        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )

        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )

    else:
        train_sampler = None
        val_sampler = None

    common_kwargs = {
        "batch_size": micro_batch_size,
        "num_workers": num_workers,
        "pin_memory": True,
        "persistent_workers": num_workers > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=True,
        **common_kwargs,
    )

    val_loader = DataLoader(
        val_dataset,
        sampler=val_sampler,
        shuffle=False,
        drop_last=False,
        **common_kwargs,
    )

    return train_loader, val_loader
