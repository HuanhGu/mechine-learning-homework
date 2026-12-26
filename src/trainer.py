"""Training loop, validation-based model selection and evaluation."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .data import augment_batch
from .model import MLP
from .optim import make_optimizer
from .utils import save_checkpoint, save_json, to_jsonable

DEFAULT_CONFIG: dict[str, Any] = {
    "hidden_sizes": [512],
    "activation": "relu",
    "dropout": 0.0,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "l1_weight_decay": 0.0,
    "loss": "cross_entropy",
    "normalization": "standard",
    "early_stop_patience": 0,
    "epochs": 40,
    "batch_size": 128,
    "seed": 0,
    "augment": False,
    "hflip": True,
    "max_shift": 4,
    "lr_schedule": "constant",
    "lr_min": 0.0,
}


def merge_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    if config:
        unknown = set(config) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        merged.update(config)
    merged["hidden_sizes"] = list(merged["hidden_sizes"])
    return merged


def learning_rate_at(config: dict[str, Any], epoch: int) -> float:
    """Learning rate for 1-indexed epoch."""
    lr = float(config["lr"])
    schedule = str(config.get("lr_schedule", "constant")).lower()
    epochs = int(config["epochs"])
    if schedule == "constant" or epochs <= 1:
        return lr
    if schedule == "cosine":
        lr_min = float(config.get("lr_min", 0.0))
        progress = min(max((epoch - 1) / (epochs - 1), 0.0), 1.0)
        return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unknown lr_schedule '{schedule}'")


def build_model(config: dict[str, Any], seed: int | None = None) -> MLP:
    return MLP(
        in_features=3072,
        hidden_sizes=config["hidden_sizes"],
        num_classes=10,
        activation=config["activation"],
        dropout=config.get("dropout", 0.0),
        seed=config["seed"] if seed is None else seed,
        weight_decay=config["weight_decay"],
        loss=config.get("loss", "cross_entropy"),
        l1_weight_decay=config.get("l1_weight_decay", 0.0),
    )


def train_model(
    config: dict[str, Any] | None,
    data: dict[str, Any],
    *,
    evaluate_test: bool = False,
    checkpoint_path: str | Path | None = None,
    result_path: str | Path | None = None,
    verbose: bool = True,
    log_every: int = 10,
) -> tuple[MLP, dict[str, Any]]:
    """Train an MLP, select the checkpoint with best validation accuracy."""
    cfg = merge_config(config)
    if cfg["optimizer"] not in {
        "sgd",
        "momentum",
        "nesterov",
        "rmsprop",
        "adam",
        "adagrad",
        "adamax",
    }:
        raise ValueError(f"Unknown optimizer '{cfg['optimizer']}'")
    if cfg["epochs"] <= 0:
        raise ValueError("epochs must be positive")

    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    n_train = len(x_train)

    model = build_model(cfg)
    optimizer = make_optimizer(
        cfg["optimizer"],
        model.parameters(),
        lr=cfg["lr"],
        momentum=cfg["momentum"],
    )

    # Separate generators: model init/dropout, batch order, augmentation.
    shuffle_rng = np.random.default_rng(int(cfg["seed"]) + 10_000)
    augment_rng = np.random.default_rng(int(cfg["seed"]) + 20_000)

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, np.ndarray] | None = None
    early_stopped = False

    if verbose:
        print(
            f"Training {cfg['optimizer']} | hidden={cfg['hidden_sizes']} "
            f"act={cfg['activation']} loss={cfg['loss']} "
            f"dropout={cfg['dropout']} wd={cfg['weight_decay']} lr={cfg['lr']} "
            f"epochs={cfg['epochs']} batch={cfg['batch_size']} "
            f"params={model.num_parameters():,}"
        )

    start_time = time.perf_counter()
    for epoch in range(1, int(cfg["epochs"]) + 1):
        epoch_start = time.perf_counter()
        current_lr = learning_rate_at(cfg, epoch)
        optimizer.lr = current_lr

        permutation = shuffle_rng.permutation(n_train)
        train_loss_sum = 0.0
        train_correct = 0

        for start in range(0, n_train, int(cfg["batch_size"])):
            batch_idx = permutation[start : start + int(cfg["batch_size"])]
            xb = x_train[batch_idx]
            yb = y_train[batch_idx]
            if cfg["augment"]:
                xb = augment_batch(
                    xb,
                    augment_rng,
                    hflip=bool(cfg["hflip"]),
                    max_shift=int(cfg["max_shift"]),
                )

            loss, logits, grads = model.loss_and_grad(
                xb,
                yb,
                training=True,
                weight_decay=float(cfg["weight_decay"]),
            )
            optimizer.step(grads)

            batch_len = len(batch_idx)
            train_loss_sum += loss * batch_len
            train_correct += int((logits.argmax(axis=1) == yb).sum())

        train_loss = train_loss_sum / n_train
        train_acc = train_correct / n_train
        val_metrics = model.evaluate(x_val, y_val, weight_decay=float(cfg["weight_decay"]))
        val_loss = float(val_metrics["loss"])
        val_acc = float(val_metrics["accuracy"])

        improved = val_acc > best_val_acc + 1e-12 or (
            abs(val_acc - best_val_acc) <= 1e-12 and val_loss < best_val_loss
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = model.state_dict()

        epoch_time = time.perf_counter() - epoch_start
        history.append(
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": float(train_loss),
                "train_accuracy": float(train_acc),
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "time_sec": float(epoch_time),
                "is_best": bool(improved),
            }
        )

        if verbose and (epoch == 1 or epoch % log_every == 0 or epoch == cfg["epochs"]):
            star = "*" if improved else " "
            print(
                f"  epoch {epoch:3d}/{cfg['epochs']} {star} "
                f"lr={current_lr:.2e} train_loss={train_loss:.4f} "
                f"train_acc={train_acc:.4f} val_loss={val_loss:.4f} "
                f"val_acc={val_acc:.4f} ({epoch_time:.1f}s)",
                flush=True,
            )

        patience = int(cfg.get("early_stop_patience", 0))
        if patience > 0 and epoch - best_epoch >= patience:
            early_stopped = True
            if verbose:
                print(
                    f"  early stopping at epoch {epoch}: no improvement for "
                    f"{patience} epochs (best epoch {best_epoch})",
                    flush=True,
                )
            break

    total_time = time.perf_counter() - start_time
    if best_state is None:
        best_state = model.state_dict()
    model.load_state_dict(best_state)
    model.set_training(False)

    result: dict[str, Any] = {
        "config": cfg,
        "model_config": model.config(),
        "num_parameters": model.num_parameters(),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "best_val_accuracy": float(best_val_acc),
        "epochs_run": int(len(history)),
        "early_stopped": bool(early_stopped),
        "train_time_sec": float(total_time),
        "history": history,
    }

    if evaluate_test:
        test_metrics = model.evaluate(
            data["x_test"], data["y_test"], weight_decay=float(cfg["weight_decay"])
        )
        result["test_loss"] = float(test_metrics["loss"])
        result["test_accuracy"] = float(test_metrics["accuracy"])

    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            model,
            cfg,
            mean=data.get("mean"),
            std=data.get("std"),
        )
    if result_path is not None:
        save_json(result_path, to_jsonable(result))

    if verbose:
        print(
            f"Best epoch {best_epoch}: val_acc={best_val_acc:.4f} "
            f"val_loss={best_val_loss:.4f} | time={total_time:.1f}s"
        )
        if evaluate_test:
            print(
                f"Test: acc={result['test_accuracy']:.4f} "
                f"loss={result['test_loss']:.4f}"
            )

    return model, result
