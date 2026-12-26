#!/usr/bin/env python3
"""Summarize validation experiments, export CSV tables and generate figures."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.run_experiments import define_studies
from src.data import CLASS_NAMES, get_data
from src.model import MLP
from src.utils import load_checkpoint, save_json

RESULTS = ROOT / "results"
STUDY_DIR = RESULTS / "studies"
TABLE_DIR = RESULTS / "tables"
FIGURE_DIR = RESULTS / "figures"

DISPLAY_NAMES = {
    "linear": "Linear softmax",
    "mlp_512": "MLP 512",
    "cross_entropy": "Cross-entropy",
    "mse": "MSE (softmax)",
    "sgd": "SGD",
    "momentum": "Momentum",
    "adam": "Adam",
    "full_batch": "Full batch (45k)",
    "mini_batch_128": "Mini-batch 128",
    "online": "Online (batch 1)",
    "dropout_0.0": "Baseline",
    "dropout_0.3": "Dropout 0.3",
    "wd_1e-3": "L2 (wd 1e-3)",
    "l1_1e-4": "L1 1e-4",
    "standard": "Standardized (z-score)",
    "unit": "[0, 1] scaling",
    "none": "Raw [0, 255]",
    "fixed_40": "Fixed 40 epochs",
    "early_stop_p5": "Early stop (patience 5)",
    "baseline": "Baseline (no aug)",
    "cosine": "Cosine LR",
    "aug_cosine": "Augmentation + cosine",
}


def load_result(study: str, name: str) -> dict[str, Any] | None:
    path = STUDY_DIR / study / f"{name}.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_study(study: str) -> list[tuple[str, dict[str, Any]]]:
    ordered_names = [name for name, _ in define_studies().get(study, [])]
    runs = []
    for name in ordered_names:
        result = load_result(study, name)
        if result is not None:
            runs.append((name, result))
    return runs


def save_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def summary_rows(runs: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for name, result in runs:
        cfg = result["config"]
        rows.append(
            {
                "run": name,
                "hidden_sizes": "-".join(map(str, cfg["hidden_sizes"])) or "none",
                "dropout": cfg["dropout"],
                "weight_decay": cfg["weight_decay"],
                "l1_weight_decay": cfg.get("l1_weight_decay", 0.0),
                "optimizer": cfg["optimizer"],
                "lr": cfg["lr"],
                "loss": cfg.get("loss", "cross_entropy"),
                "normalization": cfg.get("normalization", "standard"),
                "early_stop_patience": cfg.get("early_stop_patience", 0),
                "batch_size": cfg["batch_size"],
                "epochs": cfg["epochs"],
                "epochs_run": result.get("epochs_run", cfg["epochs"]),
                "early_stopped": result.get("early_stopped", False),
                "lr_schedule": cfg.get("lr_schedule", "constant"),
                "augment": cfg["augment"],
                "params": result["num_parameters"],
                "best_epoch": result["best_epoch"],
                "val_accuracy": round(result["best_val_accuracy"], 4),
                "val_loss": round(result["best_val_loss"], 4),
                "train_time_sec": round(result["train_time_sec"], 1),
            }
        )
    return rows


def plot_accuracy_curves(ax: plt.Axes, runs: list[tuple[str, dict[str, Any]]]) -> None:
    for name, result in runs:
        history = result["history"]
        epochs = [h["epoch"] for h in history]
        values = [h["val_accuracy"] for h in history]
        marker = "o" if len(epochs) <= 2 else None
        ax.plot(
            epochs,
            values,
            label=DISPLAY_NAMES.get(name, name),
            linewidth=1.8,
            marker=marker,
            markersize=5,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.grid(True, alpha=0.3)


def plot_best_bar(ax: plt.Axes, runs: list[tuple[str, dict[str, Any]]]) -> None:
    names = [DISPLAY_NAMES.get(name, name) for name, _ in runs]
    values = [result["best_val_accuracy"] for _, result in runs]
    bars = ax.bar(names, values, color="#4C78A8")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0, max(values) * 1.12)
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.3)


def make_comparison_figure(
    study: str,
    output_name: str,
    title: str,
) -> None:
    runs = load_study(study)
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    plot_accuracy_curves(axes[0], runs)
    axes[0].set_title("Validation accuracy during training")
    axes[0].legend(fontsize=8)
    plot_best_bar(axes[1], runs)
    axes[1].set_title("Best validation accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / output_name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_early_stopping_figure() -> None:
    runs = load_study("early_stopping")
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    plot_accuracy_curves(axes[0], runs)
    axes[0].set_title("Validation accuracy")
    axes[0].legend(fontsize=8)
    for _, result in runs:
        axes[0].axvline(result["epochs_run"], linestyle="--", alpha=0.4)

    labels = [DISPLAY_NAMES.get(name, name) for name, _ in runs]
    times = [result["train_time_sec"] for _, result in runs]
    bars = axes[1].bar(labels, times, color="#4C78A8")
    for bar, (_, result) in zip(bars, runs):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{result['train_time_sec']:.1f}s\n{result['epochs_run']} ep\n"
            f"acc={result['best_val_accuracy'] * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_ylabel("Training time (s)")
    axes[1].set_title("Training cost vs best validation accuracy")
    axes[1].set_ylim(0, max(times) * 1.3)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.suptitle("Early stopping study (MLP 256, max 40 epochs, validation set)")
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "early_stopping.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_final_outputs() -> None:
    result_path = RESULTS / "final" / "final.json"
    checkpoint_path = ROOT / "checkpoints" / "final_model.npz"
    if not result_path.exists() or not checkpoint_path.exists():
        print("Final result/checkpoint not found; skipping final figures.")
        return
    with result_path.open("r", encoding="utf-8") as f:
        result = json.load(f)

    save_csv(
        TABLE_DIR / "final.csv",
        [
            {
                "hidden_sizes": "-".join(map(str, result["config"]["hidden_sizes"])),
                "dropout": result["config"]["dropout"],
                "weight_decay": result["config"]["weight_decay"],
                "optimizer": result["config"]["optimizer"],
                "lr": result["config"]["lr"],
                "epochs": result["config"]["epochs"],
                "augment": result["config"]["augment"],
                "params": result["num_parameters"],
                "best_epoch": result["best_epoch"],
                "val_accuracy": round(result["best_val_accuracy"], 4),
                "val_loss": round(result["best_val_loss"], 4),
                "test_accuracy": round(result["test_accuracy"], 4),
                "test_loss": round(result["test_loss"], 4),
                "train_time_sec": round(result["train_time_sec"], 1),
            }
        ],
        [
            "hidden_sizes",
            "dropout",
            "weight_decay",
            "optimizer",
            "lr",
            "epochs",
            "augment",
            "params",
            "best_epoch",
            "val_accuracy",
            "val_loss",
            "test_accuracy",
            "test_loss",
            "train_time_sec",
        ],
    )

    history = result["history"]
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Validation loss")
    axes[0].axvline(result["best_epoch"], color="gray", linestyle="--", label="Best epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="Train accuracy")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="Validation accuracy")
    axes[1].axvline(result["best_epoch"], color="gray", linestyle="--", label="Best epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle(
        f"Final model: val acc={result['best_val_accuracy']:.4f}, "
        f"test acc={result['test_accuracy']:.4f}"
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "final_training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    state, config = load_checkpoint(checkpoint_path)
    model = MLP(
        in_features=3072,
        hidden_sizes=config["hidden_sizes"],
        num_classes=10,
        dropout=config.get("dropout", 0.0),
        seed=config["seed"],
        weight_decay=config["weight_decay"],
        loss=config.get("loss", "cross_entropy"),
        l1_weight_decay=config.get("l1_weight_decay", 0.0),
    )
    model.load_state_dict(state)
    data = get_data(data_dir=ROOT / "data")
    logits = model.predict_logits(data["x_test"])
    predictions = logits.argmax(axis=1)
    labels = data["y_test"]
    accuracy = float((predictions == labels).mean())

    confusion = np.zeros((10, 10), dtype=np.int64)
    for true_label, pred_label in zip(labels, predictions):
        confusion[int(true_label), int(pred_label)] += 1
    per_class_accuracy = confusion.diagonal() / confusion.sum(axis=1)
    save_json(
        RESULTS / "final" / "final_test_analysis.json",
        {
            "accuracy": accuracy,
            "per_class_accuracy": {
                CLASS_NAMES[i]: float(per_class_accuracy[i]) for i in range(10)
            },
            "confusion_matrix": confusion.tolist(),
            "num_test_samples": int(len(labels)),
        },
    )

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"Confusion matrix on CIFAR-10 test set (accuracy={accuracy:.2%})")
    threshold = confusion.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(
                j,
                i,
                str(confusion[i, j]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if confusion[i, j] > threshold else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "final_confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_comparison_figure(
        "architecture",
        "classifier_comparison.png",
        "Linear softmax vs. MLP (validation set, 20 epochs)",
    )
    make_comparison_figure(
        "loss",
        "loss_comparison.png",
        "Loss function comparison (MLP 256, 20 epochs, validation set)",
    )
    make_comparison_figure(
        "optimizer_comparison",
        "optimizer_comparison.png",
        "Optimizer comparison (MLP 256, 20 epochs, validation set)",
    )
    make_comparison_figure(
        "batch_size",
        "batch_size_comparison.png",
        "Full-batch vs. mini-batch vs. online GD (MLP 256, validation set)",
    )
    make_comparison_figure(
        "regularization",
        "regularization.png",
        "Regularization comparison (MLP 512, 20 epochs, validation set)",
    )
    make_comparison_figure(
        "normalization",
        "normalization_comparison.png",
        "Input normalization comparison (MLP 256, 20 epochs, validation set)",
    )
    make_early_stopping_figure()
    make_comparison_figure(
        "augmentation",
        "augmentation.png",
        "Data augmentation and cosine LR schedule (MLP 512, 20 epochs, validation set)",
    )
    make_final_outputs()

    table_specs = {
        "architecture": ["run", "hidden_sizes", "params", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        "loss": ["run", "loss", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        "optimizer_comparison": ["run", "optimizer", "lr", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        "batch_size": ["run", "batch_size", "epochs", "epochs_run", "lr", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        "regularization": ["run", "dropout", "weight_decay", "l1_weight_decay", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        "normalization": ["run", "normalization", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        "early_stopping": ["run", "early_stop_patience", "epochs", "epochs_run", "early_stopped", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        "augmentation": ["run", "augment", "lr_schedule", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
    }
    for study, fields in table_specs.items():
        runs = load_study(study)
        rows = summary_rows(runs)
        if rows:
            save_csv(TABLE_DIR / f"{study}.csv", rows, fields)
        print(f"\n== {study} ==")
        for row in rows:
            print(
                f"{row['run']:>18} | params={row['params']:>9,} | "
                f"best_ep={row['best_epoch']:>3} | "
                f"val_acc={row['val_accuracy']:.4f} | val_loss={row['val_loss']:.4f} | "
                f"time={row['train_time_sec']}s"
            )


if __name__ == "__main__":
    main()
