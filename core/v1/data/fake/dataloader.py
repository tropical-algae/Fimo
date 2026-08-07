import torch

from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


class RandomTokenDataset(Dataset):
    def __init__(
        self,
        num_samples: int,
        seq_len: int,
        vocab_size: int,
        seed: int = 42,
    ):
        super().__init__()

        generator = torch.Generator()
        generator.manual_seed(seed)

        self.data = torch.randint(
            low=0,
            high=vocab_size,
            size=(num_samples, seq_len),
            dtype=torch.long,
            generator=generator,
        )

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, index):
        input_ids = self.data[index]

        return {
            "input_ids": input_ids,
            "labels": input_ids.clone(),
        }


def build_dataloaders(
    rank: int,
    world_size: int,
    vocab_size: int,
    seq_len: int,
    micro_batch_size: int,
):
    train_dataset = RandomTokenDataset(
        num_samples=1024,
        seq_len=seq_len,
        vocab_size=vocab_size,
        seed=42,
    )

    eval_dataset = RandomTokenDataset(
        num_samples=128,
        seq_len=seq_len,
        vocab_size=vocab_size,
        seed=43,
    )

    # ========================================================
    # Sampler
    # ========================================================

    if world_size > 1:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=42,
        )

        eval_sampler = DistributedSampler(
            eval_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )

    else:
        train_sampler = None
        eval_sampler = None

    # ========================================================
    # DataLoader
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=micro_batch_size,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=micro_batch_size,
        sampler=eval_sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, eval_loader


# def build_dataloaders(
#     rank: int,
#     world_size: int,
# ):
#     """
#     TODO:
#     后续在 data milestone 中实现。

#     Trainer 要求 batch 格式：

#         {
#             "input_ids": LongTensor[B, T],
#             "labels": LongTensor[B, T],
#         }

#     pretraining 中通常：

#         labels == input_ids
#     """

#     raise NotImplementedError

