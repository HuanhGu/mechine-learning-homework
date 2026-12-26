"""CIFAR-10 loading, train/validation/test splitting and preprocessing."""

from __future__ import annotations

import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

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


def _maybe_download(data_dir: Path) -> Path:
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
    return extracted


def _load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        batch = pickle.load(f, encoding="bytes")
    x = batch[b"data"].reshape(-1, 3, 32, 32).astype(np.uint8)
    y = np.asarray(batch[b"labels"], dtype=np.int64)
    return x, y


def load_cifar10(data_dir: str | Path = "data") -> dict[str, np.ndarray]:
    """Return raw CIFAR-10 arrays with shape (N, 3, 32, 32) and int64 labels."""
    root = _maybe_download(Path(data_dir))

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
    x: np.ndarray,
    y: np.ndarray,
    val_size: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split training data into train/validation, preserving class proportions."""
    if not 0 < val_size < len(y):
        raise ValueError(f"val_size must be in (0, {len(y)}), got {val_size}")

    rng = np.random.default_rng(seed)
    base, remainder = divmod(val_size, NUM_CLASSES)
    val_indices = []
    for c in range(NUM_CLASSES):
        class_indices = np.flatnonzero(y == c)
        rng.shuffle(class_indices)
        n_val = base + (1 if c < remainder else 0)
        val_indices.append(class_indices[:n_val])
    val_idx = np.concatenate(val_indices)
    # Keep a deterministic order for both splits.
    rng.shuffle(val_idx)
    train_mask = np.ones(len(y), dtype=bool)
    train_mask[val_idx] = False
    train_idx = np.flatnonzero(train_mask)

    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def compute_normalization(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std from the training split only (N, 3, 32, 32)."""
    mean = x_train.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    return mean, std


def normalize_images(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Normalize (N, 3, 32, 32) or (N, 3072) uint8/float images to float32."""
    images = np.asarray(x).reshape(-1, 3, 32, 32).astype(np.float32, copy=False)
    normalized = (images - mean[None, :, None, None]) / std[None, :, None, None]
    return np.ascontiguousarray(normalized.reshape(len(images), -1), dtype=np.float32)


def _prepare_images(
    x: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    normalization: str,
) -> np.ndarray:
    if normalization == "standard":
        return normalize_images(x, mean, std)
    if normalization == "unit":
        return np.ascontiguousarray(
            (np.asarray(x).reshape(-1, 3072).astype(np.float32) / 255.0),
            dtype=np.float32,
        )
    if normalization == "none":
        return np.ascontiguousarray(
            np.asarray(x).reshape(-1, 3072).astype(np.float32), dtype=np.float32
        )
    raise ValueError(
        f"Unknown normalization '{normalization}', expected standard/unit/none"
    )


def get_data(
    data_dir: str | Path = "data",
    val_size: int = 5000,
    seed: int = 42,
    normalization: str = "standard",
) -> dict[str, object]:
    """Load, split, and preprocess CIFAR-10.

    normalization:
      - "standard": per-channel zero mean / unit variance (train statistics only)
      - "unit": divide pixels by 255 to [0, 1]
      - "none": raw pixels in [0, 255]
    The official test set is kept untouched for final evaluation.
    """
    raw = load_cifar10(data_dir)
    x_train, y_train, x_val, y_val = stratified_split(
        raw["x_train"], raw["y_train"], val_size=val_size, seed=seed
    )
    if normalization == "standard":
        mean, std = compute_normalization(x_train)
    elif normalization in {"unit", "none"}:
        mean, std = np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)
    else:
        raise ValueError(
            f"Unknown normalization '{normalization}', expected standard/unit/none"
        )

    return {
        "x_train": _prepare_images(x_train, mean, std, normalization),
        "y_train": y_train,
        "x_val": _prepare_images(x_val, mean, std, normalization),
        "y_val": y_val,
        "x_test": _prepare_images(raw["x_test"], mean, std, normalization),
        "y_test": raw["y_test"],
        "mean": mean,
        "std": std,
        "normalization": normalization,
        "class_names": CLASS_NAMES,
    }


def augment_batch(
    x: np.ndarray,
    rng: np.random.Generator,
    hflip: bool = True,
    max_shift: int = 4,
) -> np.ndarray:
    """Apply random horizontal flips and translations to a normalized batch.

    x has shape (B, 3072) in NCHW-flattened layout. Shifted-in pixels are 0,
    which corresponds to the dataset mean after normalization.
    """
    b = len(x)
    if b == 0 or (not hflip and max_shift <= 0):
        return x
    images = x.reshape(b, 3, 32, 32).copy()

    if hflip:
        flip_mask = rng.random(b) < 0.5
        images[flip_mask] = images[flip_mask, :, :, ::-1]

    if max_shift > 0:
        padded = np.pad(
            images,
            ((0, 0), (0, 0), (max_shift, max_shift), (max_shift, max_shift)),
            mode="constant",
            constant_values=0.0,
        )
        shifts = rng.integers(-max_shift, max_shift + 1, size=(b, 2))
        y_idx = np.arange(32)[None, :] + max_shift + shifts[:, 0:1]  # (B, 32)
        x_idx = np.arange(32)[None, :] + max_shift + shifts[:, 1:2]  # (B, 32)
        batch_idx = np.arange(b)[:, None, None, None]
        channel_idx = np.arange(3)[None, :, None, None]
        # Explicit advanced indices keep the layout (B, 3, 32, 32).
        images = padded[
            batch_idx,
            channel_idx,
            y_idx[:, None, :, None],
            x_idx[:, None, None, :],
        ].astype(np.float32, copy=False)

    return np.ascontiguousarray(images.reshape(b, -1), dtype=np.float32)
