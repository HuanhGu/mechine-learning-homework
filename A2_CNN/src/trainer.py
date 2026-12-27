"""Training, validation, early stopping, checkpointing and test evaluation."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import (
    CLASS_NAMES,
    build_bundle,
    load_cifar10,
    make_loaders,
    stratified_split,
)
from .metrics import detailed_metrics
from .models import build_model, count_parameters
from .utils import now_iso, save_json, set_seed

DEFAULT_CONFIG: dict[str, Any] = {
    "data_dir": "data",
    "val_size": 5000,
    "split_seed": 42,
    "arch": "simplecnn",
    "kernel_size": 3,
    "channels": (32, 64, 128),
    "blocks_per_stage": 2,
    "norm": "batch",
    "dropout": 0.0,
    "resnet_width": None,
    "resnet_blocks": None,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 1e-4,
    "label_smoothing": 0.0,
    "mixup_alpha": 0.0,
    "epochs": 20,
    "batch_size": 128,
    "seed": 0,
    "augment": "none",
    "cutout_size": 16,
    "lr_schedule": "constant",
    "lr_min": 0.0,
    "warmup_epochs": 0,
    "early_stop_patience": 0,
    "grad_clip": 0.0,
    "num_workers": 4,
    "device": "auto",
}


def normalize_config(config: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config)
    cfg["channels"] = tuple(int(c) for c in cfg["channels"])
    if cfg.get("resnet_blocks") is not None:
        cfg["resnet_blocks"] = tuple(int(b) for b in cfg["resnet_blocks"])
    cfg["kernel_size"] = int(cfg["kernel_size"])
    cfg["blocks_per_stage"] = int(cfg["blocks_per_stage"])
    cfg["dropout"] = float(cfg["dropout"])
    cfg["lr"] = float(cfg["lr"])
    cfg["weight_decay"] = float(cfg["weight_decay"])
    cfg["label_smoothing"] = float(cfg["label_smoothing"])
    cfg["mixup_alpha"] = float(cfg["mixup_alpha"])
    cfg["lr_min"] = float(cfg["lr_min"])
    cfg["warmup_epochs"] = int(cfg["warmup_epochs"])
    cfg["epochs"] = int(cfg["epochs"])
    cfg["batch_size"] = int(cfg["batch_size"])
    cfg["seed"] = int(cfg["seed"])
    cfg["num_workers"] = int(cfg["num_workers"])
    cfg["early_stop_patience"] = int(cfg["early_stop_patience"])
    if cfg["augment"] not in {"none", "basic", "cutout"}:
        raise ValueError("augment must be one of none/basic/cutout")
    if cfg["lr_schedule"] not in {"constant", "cosine"}:
        raise ValueError("lr_schedule must be constant or cosine")
    if cfg["optimizer"] not in {"sgd", "adam", "adamw"}:
        raise ValueError("optimizer must be sgd/adam/adamw")
    if not 0.0 <= cfg["label_smoothing"] < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    if cfg["mixup_alpha"] < 0:
        raise ValueError("mixup_alpha must be >= 0")
    return cfg


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no CUDA device is available")
    return resolved


def compute_lr(epoch: int, cfg: dict[str, Any]) -> float:
    """Epoch-level learning-rate schedule (0-indexed epoch)."""
    base_lr = float(cfg["lr"])
    if cfg["lr_schedule"] == "constant":
        return base_lr
    warmup = int(cfg["warmup_epochs"])
    epochs = int(cfg["epochs"])
    if warmup > 0 and epoch < warmup:
        return base_lr * float(epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, epochs - warmup - 1)
    progress = min(max(progress, 0.0), 1.0)
    lr_min = float(cfg["lr_min"])
    return lr_min + 0.5 * (base_lr - lr_min) * (1.0 + math.cos(math.pi * progress))


def make_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """Create optimizer with weight decay only on convolutional/linear weights."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lowered = name.lower()
        is_norm_or_bias = (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in lowered
            or "bn" in lowered
        )
        if is_norm_or_bias:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": cfg["weight_decay"]})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})

    optimizer_name = cfg["optimizer"]
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            groups,
            lr=cfg["lr"],
            momentum=cfg["momentum"],
            nesterov=bool(cfg["nesterov"]) and cfg["momentum"] > 0,
        )
    if optimizer_name == "adam":
        return torch.optim.Adam(groups, lr=cfg["lr"])
    if optimizer_name == "adamw":
        return torch.optim.AdamW(groups, lr=cfg["lr"])
    raise ValueError(f"Unknown optimizer '{optimizer_name}'")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a model with plain cross-entropy and return logits/labels too."""
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum = F.cross_entropy(logits, labels, reduction="sum")
        total_loss += float(loss_sum.item())
        total += int(labels.size(0))
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "logits": logits_np,
        "labels": labels_np,
    }


def train_model(
    config: dict[str, Any],
    raw: dict[str, np.ndarray] | None = None,
    train_idx: np.ndarray | None = None,
    val_idx: np.ndarray | None = None,
    *,
    evaluate_test: bool = False,
    checkpoint_path: str | Path | None = None,
    result_path: str | Path | None = None,
    verbose: bool = True,
    log_every: int = 5,
    device: str | torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train one model, select the best checkpoint on validation data.

    The official test set is only loaded and evaluated when ``evaluate_test``
    is True (reserved for the final model).
    """
    cfg = normalize_config(config)
    if cfg["augment"] not in {"none", "basic", "cutout"}:
        raise ValueError("Unknown augmentation")
    set_seed(cfg["seed"])
    dev = resolve_device(device if device is not None else cfg["device"])
    run_start = time.perf_counter()
    load_start = time.perf_counter()

    if raw is None:
        raw = load_cifar10(cfg["data_dir"])
    if train_idx is None or val_idx is None:
        train_idx, val_idx = stratified_split(
            raw["y_train"], val_size=cfg["val_size"], seed=cfg["split_seed"]
        )
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)

    bundle = build_bundle(
        raw,
        train_idx,
        val_idx,
        augment=cfg["augment"],
        cutout_size=cfg["cutout_size"],
        include_test=evaluate_test,
    )
    train_loader, val_loader, test_loader = make_loaders(
        bundle,
        batch_size=cfg["batch_size"],
        seed=cfg["seed"],
        num_workers=cfg["num_workers"],
    )
    data_time = time.perf_counter() - load_start

    model = build_model(cfg).to(dev)
    num_parameters = count_parameters(model)
    optimizer = make_optimizer(model, cfg)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improve = 0
    stopped_early = False
    train_start = time.perf_counter()

    for epoch in range(cfg["epochs"]):
        epoch_start = time.perf_counter()
        lr = compute_lr(epoch, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        model.train()
        train_loss_sum = 0.0
        train_correct = 0.0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(dev, non_blocking=True)
            labels = labels.to(dev, non_blocking=True)
            batch_size = int(labels.size(0))
            optimizer.zero_grad(set_to_none=True)

            if cfg["mixup_alpha"] > 0:
                lam = float(
                    torch.distributions.Beta(
                        cfg["mixup_alpha"], cfg["mixup_alpha"]
                    ).sample().item()
                )
                permutation = torch.randperm(batch_size, device=dev)
                mixed_images = lam * images + (1.0 - lam) * images[permutation]
                logits = model(mixed_images)
                loss = lam * criterion(logits, labels) + (1.0 - lam) * criterion(
                    logits, labels[permutation]
                )
                predictions = logits.argmax(dim=1)
                batch_acc = lam * (
                    (predictions == labels).float().mean()
                ) + (1.0 - lam) * (
                    (predictions == labels[permutation]).float().mean()
                )
                train_correct += float(batch_acc.item()) * batch_size
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                predictions = logits.argmax(dim=1)
                train_correct += int((predictions == labels).sum().item())

            loss.backward()
            if cfg["grad_clip"] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()

            train_loss_sum += float(loss.item()) * batch_size
            train_total += batch_size

        train_loss = train_loss_sum / max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        val_eval = evaluate_loader(model, val_loader, dev)
        val_loss = float(val_eval["loss"])
        val_acc = float(val_eval["accuracy"])
        epoch_time = time.perf_counter() - epoch_start

        improved = (val_acc > best_val_acc + 1e-12) or (
            abs(val_acc - best_val_acc) <= 1e-12 and val_loss < best_val_loss - 1e-12
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        history.append(
            {
                "epoch": epoch + 1,
                "lr": lr,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "epoch_time_sec": epoch_time,
            }
        )

        should_log = (
            verbose
            and (
                epoch == 0
                or (log_every > 0 and (epoch + 1) % log_every == 0)
                or epoch + 1 == cfg["epochs"]
                or epoch + 1 == best_epoch
            )
        )
        if should_log:
            print(
                f"Epoch {epoch + 1:03d}/{cfg['epochs']} lr={lr:.5f} "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"({epoch_time:.1f}s)"
            )

        if (
            cfg["early_stop_patience"] > 0
            and epochs_without_improve >= cfg["early_stop_patience"]
        ):
            stopped_early = True
            if verbose:
                print(
                    f"Early stopping at epoch {epoch + 1} "
                    f"(no improvement for {cfg['early_stop_patience']} epochs)"
                )
            break

    train_time = time.perf_counter() - train_start
    if best_state is None:
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
    model.load_state_dict(best_state)
    model.to(dev)
    model.eval()

    val_detailed = detailed_metrics(*_eval_arrays(model, val_loader, dev))
    test_detailed = None
    if test_loader is not None:
        test_logits, test_labels = _eval_arrays(model, test_loader, dev)
        test_detailed = detailed_metrics(test_logits, test_labels)

    total_time = time.perf_counter() - run_start
    result: dict[str, Any] = {
        "config": cfg,
        "arch": cfg["arch"],
        "num_parameters": num_parameters,
        "device": str(dev),
        "data": {
            "train_size": len(bundle.train),
            "val_size": len(bundle.val),
            "test_size": len(bundle.test) if bundle.test is not None else None,
            "mean": np.asarray(bundle.mean).tolist(),
            "std": np.asarray(bundle.std).tolist(),
        },
        "history": history,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "stopped_early": stopped_early,
        "best_val_accuracy": float(val_detailed["accuracy"]),
        "best_val_loss": float(val_detailed["loss"]),
        "val": val_detailed,
        "train_time_sec": train_time,
        "data_time_sec": data_time,
        "total_time_sec": total_time,
        "timestamp": now_iso(),
    }
    if test_detailed is not None:
        result["test"] = test_detailed
        if verbose:
            print(
                f"[test] loss={test_detailed['loss']:.4f} "
                f"acc={test_detailed['accuracy']:.4f}"
            )
    if verbose:
        print(
            f"[best] epoch={best_epoch} val_loss={best_val_loss:.4f} "
            f"val_acc={best_val_acc:.4f} params={num_parameters} "
            f"time={train_time:.1f}s"
        )

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state,
                "config": cfg,
                "mean": np.asarray(bundle.mean).tolist(),
                "std": np.asarray(bundle.std).tolist(),
                "best_epoch": best_epoch,
                "best_val_accuracy": result["best_val_accuracy"],
                "best_val_loss": result["best_val_loss"],
                "num_parameters": num_parameters,
                "class_names": CLASS_NAMES,
            },
            checkpoint_path,
        )
    if result_path is not None:
        save_json(result_path, result)

    return model, result


def _eval_arrays(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    evaluation = evaluate_loader(model, loader, device)
    return evaluation["logits"], evaluation["labels"]
