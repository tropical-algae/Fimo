from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PackedTokenDataset(Dataset):
    """
    Fixed-length views over a continuous uint16 token stream.

    File:

        doc1 ... EOT doc2 ... EOT doc3 ...

    Dataset:

        sample 0 = token[0:seq_len]
        sample 1 = token[seq_len:2*seq_len]
        ...
    """

    def __init__(self, path: str | Path, seq_len: int) -> None:
        super().__init__()

        self.path = Path(path)
        self.seq_len = seq_len

        if not self.path.exists():
            raise FileNotFoundError(self.path)

        if seq_len <= 1:
            raise ValueError("seq_len must be > 1")

        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.num_tokens = len(self.tokens)
        self.num_sequences = (self.num_tokens // self.seq_len)

        if self.num_sequences == 0:
            raise ValueError(f"{self.path} contains only {self.num_tokens} tokens; seq_len={seq_len}")

    def __len__(self) -> int:
        return self.num_sequences

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index < 0:
            index += self.num_sequences

        if index < 0 or index >= self.num_sequences:
            raise IndexError(index)

        start = index * self.seq_len
        end = start + self.seq_len

        token_ids = np.asarray(self.tokens[start:end], dtype=np.int64)
        input_ids = torch.from_numpy(token_ids)

        return {
            "input_ids": input_ids,
            "labels": input_ids.clone(),
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"path={self.path!s}, "
            f"seq_len={self.seq_len}, "
            f"tokens={self.num_tokens:,}, "
            f"sequences={self.num_sequences:,}"
            f")"
        )
