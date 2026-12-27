"""Unit tests for data, models, metrics, schedules and the training loop."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import (
    ImageDataset,
    compute_normalization,
    prepare_images,
    stratified_kfold_indices,
    stratified_split,
)
from src.metrics import (
    confusion_matrix,
    evaluate_logits,
    expected_calibration_error,
    fit_temperature,
    softmax_np,
)
from src.models import ResNetCIFAR, SimpleCNN, build_model, count_parameters
from src.trainer import compute_lr, normalize_config, train_model
from src.utils import set_seed


def make_raw(n_train: int = 600, n_test: int = 200) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    x_train = rng.integers(0, 256, size=(n_train, 3, 32, 32), dtype=np.uint8)
    x_test = rng.integers(0, 256, size=(n_test, 3, 32, 32), dtype=np.uint8)
    y_train = np.tile(np.arange(10, dtype=np.int64), n_train // 10 + 1)[:n_train]
    y_test = np.tile(np.arange(10, dtype=np.int64), n_test // 10 + 1)[:n_test]
    return {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}


def test_stratified_split_proportions() -> None:
    y = np.tile(np.arange(10), 100)
    train_idx, val_idx = stratified_split(y, val_size=100, seed=42)
    assert len(train_idx) == 900
    assert len(val_idx) == 100
    assert len(np.intersect1d(train_idx, val_idx)) == 0
    assert np.array_equal(np.bincount(y[val_idx]), np.full(10, 10))
    assert np.array_equal(np.sort(np.concatenate([train_idx, val_idx])), np.arange(1000))


def test_stratified_kfold_covers_every_sample_once() -> None:
    y = np.tile(np.arange(10), 60)
    folds = stratified_kfold_indices(y, n_splits=5, seed=7)
    assert len(folds) == 5
    seen = np.concatenate([val for _, val in folds])
    assert len(seen) == len(y)
    assert np.array_equal(np.sort(seen), np.arange(len(y)))
    for train_idx, val_idx in folds:
        assert len(val_idx) == 120
        assert np.array_equal(np.bincount(y[val_idx]), np.full(10, 12))
        assert len(train_idx) == 480
        assert len(np.intersect1d(train_idx, val_idx)) == 0


def test_normalization_uses_training_subset() -> None:
    raw = make_raw()
    train_idx = np.arange(100)
    mean, std = compute_normalization(raw["x_train"], train_idx)
    expected = raw["x_train"][train_idx].astype(np.float64) / 255.0
    assert np.allclose(mean, expected.mean(axis=(0, 2, 3)), atol=1e-6)
    assert np.allclose(std, expected.std(axis=(0, 2, 3)), atol=1e-5)
    images = prepare_images(raw["x_train"][:4], mean, std)
    assert images.shape == (4, 3, 32, 32)
    assert images.dtype == torch.float32
    assert abs(float(images.mean())) < 2.0


def test_dataset_augmentation_and_determinism() -> None:
    raw = make_raw()
    mean, std = compute_normalization(raw["x_train"], np.arange(400))
    images = prepare_images(raw["x_train"], mean, std)
    indices = np.arange(20)
    clean = ImageDataset(images, raw["y_train"], indices, augment="none")
    clean_img, label = clean[0]
    assert clean_img.shape == (3, 32, 32)
    assert label == 0
    assert torch.equal(clean_img, images[0])

    set_seed(1)
    aug_a = ImageDataset(images, raw["y_train"], indices, augment="cutout")
    sample_a = aug_a[0][0]
    set_seed(1)
    aug_b = ImageDataset(images, raw["y_train"], indices, augment="cutout")
    sample_b = aug_b[0][0]
    assert torch.allclose(sample_a, sample_b)
    assert sample_a.shape == (3, 32, 32)
    # Cutout fills a 16x16 region with zeros, so at least ~256 zeros exist.
    assert int((sample_a == 0).sum().item()) >= 200


@pytest.mark.parametrize("kernel_size", [1, 3, 5, 7])
def test_simplecnn_kernel_sizes_forward(kernel_size: int) -> None:
    model = SimpleCNN(
        channels=(8, 16),
        blocks_per_stage=1,
        kernel_size=kernel_size,
        dropout=0.2,
        norm="batch",
    )
    x = torch.randn(3, 3, 32, 32)
    model.eval()
    with torch.no_grad():
        out = model(x)
    assert out.shape == (3, 10)
    assert count_parameters(model) > 0


@pytest.mark.parametrize("norm", ["batch", "group", "layer", "instance", "none"])
def test_simplecnn_normalization_variants(norm: str) -> None:
    model = SimpleCNN(channels=(8,), blocks_per_stage=1, norm=norm)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)
    assert torch.isfinite(out).all()


def test_resnet_presets_and_shapes() -> None:
    set_seed(0)
    model = ResNetCIFAR(width=8, blocks=(1, 1, 1, 1))
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 10)
    assert count_parameters(model) > 0

    r18 = build_model({"arch": "resnet18", "resnet_width": None, "resnet_blocks": None})
    r18_w32 = build_model({"arch": "resnet18_w32"})
    r34 = build_model({"arch": "resnet34"})
    assert count_parameters(r18) > 10_000_000
    assert count_parameters(r34) > 20_000_000
    assert count_parameters(r18_w32) < count_parameters(r18)


def test_learning_rate_schedule() -> None:
    cfg = normalize_config(
        {
            "lr": 0.1,
            "lr_schedule": "cosine",
            "lr_min": 0.0,
            "warmup_epochs": 2,
            "epochs": 10,
        }
    )
    lrs = [compute_lr(epoch, cfg) for epoch in range(10)]
    assert lrs[0] == pytest.approx(0.05)
    assert lrs[1] == pytest.approx(0.1)
    assert lrs[2] == pytest.approx(0.1)
    assert lrs[-1] == pytest.approx(0.0, abs=1e-9)
    assert all(lrs[i] >= lrs[i + 1] for i in range(2, 9))


def test_metrics_confusion_and_calibration() -> None:
    cm = confusion_matrix(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2]), num_classes=3)
    assert cm.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    labels = np.array([0, 1, 2, 3])
    logits = np.array(
        [
            [4.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 4.0, 0.0],
            [0.0, 0.0, 2.0, 4.0],
            [0.0, 0.0, 0.0, 4.0],
        ]
    )
    metrics = evaluate_logits(logits, labels)
    assert metrics["accuracy"] == 0.5
    assert expected_calibration_error(softmax_np(logits), labels) > 0.0
    temperature = fit_temperature(logits, labels)
    assert temperature > 1.0
    scaled_nll = evaluate_logits(logits / temperature, labels)["nll"]
    assert scaled_nll < metrics["nll"]


def test_train_model_tiny_end_to_end(tmp_path) -> None:
    raw = make_raw(n_train=400, n_test=100)
    config = {
        "arch": "simplecnn",
        "channels": (8,),
        "blocks_per_stage": 1,
        "kernel_size": 3,
        "norm": "batch",
        "dropout": 0.2,
        "epochs": 1,
        "batch_size": 64,
        "val_size": 80,
        "num_workers": 0,
        "device": "cpu",
        "augment": "basic",
        "seed": 0,
    }
    checkpoint = tmp_path / "model.pt"
    result_path = tmp_path / "result.json"
    _, result = train_model(
        config,
        raw=raw,
        evaluate_test=True,
        checkpoint_path=checkpoint,
        result_path=result_path,
        verbose=False,
    )
    assert checkpoint.exists() and result_path.exists()
    assert result["best_epoch"] == 1
    assert 0.0 <= result["best_val_accuracy"] <= 1.0
    assert "test" in result
    assert len(result["test"]["confusion_matrix"]) == 10
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert "state_dict" in saved
    assert "test" not in saved


def test_train_model_mixup_and_label_smoothing(tmp_path) -> None:
    raw = make_raw(n_train=300, n_test=60)
    config = {
        "arch": "simplecnn",
        "channels": (8,),
        "blocks_per_stage": 1,
        "norm": "group",
        "dropout": 0.1,
        "epochs": 1,
        "batch_size": 32,
        "val_size": 60,
        "num_workers": 0,
        "device": "cpu",
        "augment": "cutout",
        "label_smoothing": 0.1,
        "mixup_alpha": 0.2,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "seed": 3,
    }
    _, result = train_model(
        config, raw=raw, evaluate_test=False, verbose=False
    )
    assert result["epochs_run"] == 1
    assert "test" not in result
    assert np.isfinite(result["best_val_loss"])
