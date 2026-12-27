"""CIFAR-10 loading, stratified splits/folds, normalization and augmentation."""

from __future__ import annotations

import pickle
import random
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
NUM_CLASSES = 10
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


def ensure_cifar10(data_dir: str | Path = "data") -> Path:
    """Return the extracted CIFAR-10 directory, extracting/downloading if needed."""
    data_dir = Path(data_dir)
    extracted = data_dir / "cifar-10-batches-py"
    if (extracted / "data_batch_1").exists():
        return extracted

    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "cifar-10-python.tar.gz"
    if not archive.exists():
        print(f"Downloading CIFAR-10 to {archive} ...")
        urllib.request.urlretrieve(URL, archive)
    print(f"Extracting {archive} ...")
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(data_dir, filter="data")
        except TypeError:  # Python < 3.12
            tar.extractall(data_dir)
    if not (extracted / "data_batch_1").exists():
        raise RuntimeError(f"Failed to prepare CIFAR-10 under {data_dir}")
    return extracted


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        batch = pickle.load(f, encoding="bytes")
    x = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8)
    y = np.asarray(batch[b"labels"], dtype=np.int64)
    return x, y


def load_cifar10(data_dir: str | Path = "data") -> dict[str, np.ndarray]:
    """Load raw CIFAR-10 arrays: (N, 3, 32, 32) uint8 images and int64 labels."""
    root = ensure_cifar10(data_dir)
    xs, ys = [], []
    for i in range(1, 6):
        x, y = _load_batch(root / f"data_batch_{i}")
        xs.append(x)
        ys.append(y)
    x_train = np.concatenate(xs, axis=0)
    y_train = np.concatenate(ys, axis=0)
    x_test, y_test = _load_batch(root / "test_batch")
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
    }


def stratified_split(
    y: np.ndarray,
    val_size: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split labels into train/validation indices, preserving class proportions."""
    if not 0 < val_size < len(y):
        raise ValueError(f"val_size must be in (0, {len(y)}), got {val_size}")
    rng = np.random.default_rng(seed)
    base, remainder = divmod(val_size, NUM_CLASSES)
    val_parts = []
    for c in range(NUM_CLASSES):
        class_indices = np.flatnonzero(y == c)
        rng.shuffle(class_indices)
        n_val = base + (1 if c < remainder else 0)
        val_parts.append(class_indices[:n_val])
    val_idx = np.concatenate(val_parts)
    rng.shuffle(val_idx)
    train_mask = np.ones(len(y), dtype=bool)
    train_mask[val_idx] = False
    train_idx = np.flatnonzero(train_mask)
    return train_idx, val_idx


def stratified_kfold_indices(
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold indices over the full training set."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    rng = np.random.default_rng(seed)
    folds: list[list[np.ndarray]] = [[] for _ in range(n_splits)]
    for c in range(NUM_CLASSES):
        class_indices = np.flatnonzero(y == c)
        rng.shuffle(class_indices)
        parts = np.array_split(class_indices, n_splits)
        for k, part in enumerate(parts):
            folds[k].append(part)
    result = []
    all_mask = np.ones(len(y), dtype=bool)
    for k in range(n_splits):
        val_idx = np.concatenate(folds[k])
        rng.shuffle(val_idx)
        train_mask = all_mask.copy()
        train_mask[val_idx] = False
        result.append((np.flatnonzero(train_mask), val_idx))
    return result


def compute_normalization(
    x_train: np.ndarray,
    train_idx: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std computed from the training split only."""
    sub = x_train if train_idx is None else x_train[train_idx]
    n = len(sub)
    mean = np.zeros(3, dtype=np.float64)
    std = np.zeros(3, dtype=np.float64)
    for c in range(3):
        s = 0.0
        s2 = 0.0
        for start in range(0, n, 5000):
            vals = sub[start : start + 5000, c].astype(np.float64) / 255.0
            s += float(vals.sum())
            s2 += float((vals * vals).sum())
        total = n * 32 * 32
        mean[c] = s / total
        var = max(s2 / total - mean[c] ** 2, 1e-12)
        std[c] = np.sqrt(var)
    return mean.astype(np.float32), std.astype(np.float32)


def prepare_images(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> torch.Tensor:
    """Convert uint8 (N, 3, 32, 32) images to normalized float32 tensors."""
    images = torch.from_numpy(np.ascontiguousarray(x)).float().div_(255.0)
    mean_t = torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (images - mean_t) / std_t


class ImageDataset(Dataset):
    """Dataset over pre-normalized tensors with optional on-the-fly augmentation.

    augment:
      - "none": clean image
      - "basic": random 4-pixel zero-padded crop + random horizontal flip
      - "cutout": basic augmentation + 16x16 (default) cutout filled with 0
    """

    def __init__(
        self,
        images: torch.Tensor,
        labels: np.ndarray,
        indices: np.ndarray,
        augment: str = "none",
        cutout_size: int = 16,
        crop_padding: int = 4,
    ) -> None:
        if augment not in {"none", "basic", "cutout"}:
            raise ValueError(
                f"Unknown augment '{augment}', expected none/basic/cutout"
            )
        self.images = images
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.cutout_size = int(cutout_size)
        self.crop_padding = int(crop_padding)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        idx = int(self.indices[i])
        img = self.images[idx]
        label = int(self.labels[idx])

        if self.augment != "none":
            pad = self.crop_padding
            padded = F.pad(img, (pad, pad, pad, pad), mode="constant", value=0.0)
            top = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            left = int(torch.randint(0, 2 * pad + 1, (1,)).item())
            img = padded[:, top : top + 32, left : left + 32]
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[2])

            if self.augment == "cutout" and self.cutout_size > 0:
                half = self.cutout_size // 2
                cy = int(torch.randint(0, 32, (1,)).item())
                cx = int(torch.randint(0, 32, (1,)).item())
                y1 = max(0, cy - half)
                y2 = min(32, cy + half)
                x1 = max(0, cx - half)
                x2 = min(32, cx + half)
                img = img.clone()
                img[:, y1:y2, x1:x2] = 0.0

        return img, label


@dataclass
class DataBundle:
    train: ImageDataset
    val: ImageDataset
    test: ImageDataset | None
    mean: np.ndarray
    std: np.ndarray


def build_bundle(
    raw: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    augment: str = "none",
    cutout_size: int = 16,
    include_test: bool = False,
) -> DataBundle:
    """Normalize images using train statistics and build train/val/test datasets."""
    mean, std = compute_normalization(raw["x_train"], train_idx)
    x_train = prepare_images(raw["x_train"], mean, std)
    train_ds = ImageDataset(
        x_train, raw["y_train"], train_idx, augment=augment, cutout_size=cutout_size
    )
    val_ds = ImageDataset(x_train, raw["y_train"], val_idx, augment="none")
    test_ds = None
    if include_test:
        x_test = prepare_images(raw["x_test"], mean, std)
        test_ds = ImageDataset(
            x_test,
            raw["y_test"],
            np.arange(len(raw["y_test"]), dtype=np.int64),
            augment="none",
        )
    return DataBundle(train=train_ds, val=val_ds, test=test_ds, mean=mean, std=std)


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(
    bundle: DataBundle,
    batch_size: int = 128,
    seed: int = 0,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """Create deterministic DataLoaders for train/val/test splits."""
    pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)

    def make_loader(dataset: Dataset, shuffle: bool) -> DataLoader:
        kwargs = dict(
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=_seed_worker if num_workers > 0 else None,
        )
        if shuffle:
            kwargs["generator"] = generator
        if num_workers > 0:
            kwargs["persistent_workers"] = True
        return DataLoader(dataset, **kwargs)

    train_loader = make_loader(bundle.train, shuffle=True)
    val_loader = make_loader(bundle.val, shuffle=False)
    test_loader = (
        make_loader(bundle.test, shuffle=False) if bundle.test is not None else None
    )
    return train_loader, val_loader, test_loader
