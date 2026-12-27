"""CIFAR-10 loading, deterministic train/val/test split and optional augmentation."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


class HorizontalFlipDataset(Dataset):
    """Wrap a subset and randomly horizontal-flip images with probability 0.5."""

    def __init__(self, subset: Dataset, p: float = 0.5):
        self.subset = subset
        self.p = p

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, index: int):
        x, y = self.subset[index]
        if torch.rand(1).item() < self.p:
            x = torch.flip(x, dims=[2])
        return x, y


def stratified_split_indices(
    targets, val_size: int, num_classes: int = 10, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Return train/val indices with an equal number of validation images per class."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    per_class = val_size // num_classes
    train_parts, val_parts = [], []
    for cls in range(num_classes):
        idx = np.where(targets == cls)[0]
        rng.shuffle(idx)
        val_parts.append(idx[:per_class])
        train_parts.append(idx[per_class:])
    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    return train_idx, val_idx


def get_cifar10_datasets(
    data_dir: str = "data",
    val_size: int = 5000,
    split_seed: int = 42,
    augment: bool = False,
    num_classes: int = 10,
):
    """Load CIFAR-10 as tensors in [0, 1].

    The official test set is kept untouched for final evaluation only.
    The 50k training images are split in a stratified way into train/val.
    """
    train_base = datasets.CIFAR10(
        root=data_dir, train=True, download=False, transform=transforms.ToTensor()
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=False, transform=transforms.ToTensor()
    )

    train_idx, val_idx = stratified_split_indices(
        train_base.targets, val_size=val_size, num_classes=num_classes, seed=split_seed
    )
    train_set = torch.utils.data.Subset(train_base, train_idx.tolist())
    val_set = torch.utils.data.Subset(train_base, val_idx.tolist())
    if augment:
        train_set = HorizontalFlipDataset(train_set, p=0.5)
    return train_set, val_set, test_set


def make_loaders(
    data_dir: str = "data",
    batch_size: int = 128,
    val_size: int = 5000,
    split_seed: int = 42,
    augment: bool = False,
    num_workers: int = 4,
    num_classes: int = 10,
):
    """Return train/val/test DataLoaders."""
    train_set, val_set, test_set = get_cifar10_datasets(
        data_dir=data_dir,
        val_size=val_size,
        split_seed=split_seed,
        augment=augment,
        num_classes=num_classes,
    )
    pin = torch.cuda.is_available()
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)
    return train_loader, val_loader, test_loader
