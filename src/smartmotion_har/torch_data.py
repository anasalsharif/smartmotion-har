from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import HARDatasetBundle, HARSplit


class HARTensorDataset(Dataset):
    def __init__(self, split: HARSplit):
        self.x = torch.from_numpy(split.x).float()
        self.y = torch.from_numpy(split.y).long()
        self.subjects = torch.from_numpy(split.subjects).long()

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int):
        return self.x[index], self.y[index]


@dataclass
class DataLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader


def make_dataloaders(
    bundle: HARDatasetBundle,
    batch_size: int,
    num_workers: int = 0,
) -> DataLoaders:
    train_loader = DataLoader(
        HARTensorDataset(bundle.train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        HARTensorDataset(bundle.val),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        HARTensorDataset(bundle.test),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    return DataLoaders(train=train_loader, val=val_loader, test=test_loader)
