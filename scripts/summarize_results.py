#!/usr/bin/env python3
"""Summarize experiment JSON files, export CSV tables and generate figures."""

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
from src.utils import load_checkpoint

RESULTS = ROOT / "results"
STUDY_DIR = RESULTS / "studies"
TABLE_DIR = RESULTS / "tables"
FIGURE_DIR = RESULTS / "figures"

DISPLAY_NAMES = {
    "linear": "Linear softmax",
    "mlp_256": "MLP 256",
    "mlp_512": "MLP 512",
    "mlp_1024": "MLP 1024",
    "mlp_512_256": "MLP 512-256",
    "mlp_1024_512": "MLP 1024-512",
    "mlp_1024_512_256": "MLP 1024-512-256",
    "relu": "ReLU",
    "tanh": "Tanh",
    "sigmoid": "Sigmoid",
    "sgd": "SGD",
    "momentum": "Momentum",
    "nesterov": "Nesterov",
    "rmsprop": "RMSProp",
    "adam": "Adam",
    "adagrad": "Adagrad",
    "adamax": "Adamax",
    "cross_entropy": "Cross-entropy",
    "mse": "MSE (softmax)",
    "hinge": "Hinge (SVM)",
    "full_batch": "Full batch (45k)",
    "mini_batch_512": "Mini-batch 512",
    "mini_batch_128": "Mini-batch 128",
    "mini_batch_32": "Mini-batch 32",
    "online": "Online (batch 1)",
    "standard": "Standardized (z-score)",
    "unit": "[0, 1] scaling",
    "none": "Raw [0, 255]",
    "fixed_40": "Fixed 40 epochs",
    "early_stop_p5": "Early stop (patience 5)",
    "l1_1e-5": "L1 1e-5",
    "l1_1e-4": "L1 1e-4",
    "l1_1e-3": "L1 1e-3",
    "no_augment_d0": "No aug, dropout 0",
    "no_augment_d03": "No aug, dropout 0.3",
    "flip_shift4_d0": "Flip+shift, dropout 0",
    "flip_shift4_d03": "Flip+shift, dropout 0.3",
    "flip_shift4_d03_wd1e-3": "Flip+shift, dropout 0.3, wd 1e-3",
    "flip_shift4_d03_cosine": "Flip+shift, dropout 0.3, cosine",
    "no_aug_const": "No aug, const LR",
    "no_aug_cosine": "No aug, cosine",
    "aug_const": "Flip+shift, const LR",
    "aug_d0_cosine": "Flip+shift, dropout 0, cosine",
    "aug_d02_cosine": "Flip+shift, dropout 0.2, cosine",
    "aug_d03_cosine": "Flip+shift, dropout 0.3, cosine",
}


def load_result(study: str, name: str) -> dict[str, Any] | None:
    path = STUDY_DIR / study / f"{name}.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_study(study: str) -> list[tuple[str, dict[str, Any]]]:
    studies = define_studies()
    ordered_names = [name for name, _, _ in studies.get(study, [])]
    loaded = []
    for name in ordered_names:
        result = load_result(study, name)
        if result is not None:
            loaded.append((name, result))
    return loaded


def save_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def summary_rows(runs: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for name, result in runs:
        cfg = result["config"]
        rows.append(
            {
                "run": name,
                "hidden_sizes": "-".join(map(str, cfg["hidden_sizes"])) or "none",
                "activation": cfg["activation"],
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


def plot_accuracy_curves(
    ax: plt.Axes,
    runs: list[tuple[str, dict[str, Any]]],
    metric: str = "val_accuracy",
) -> None:
    for name, result in runs:
        history = result["history"]
        epochs = [h["epoch"] for h in history]
        values = [h[metric] for h in history]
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
    ax.set_ylabel("Validation accuracy" if metric == "val_accuracy" else "Validation loss")
    ax.grid(True, alpha=0.3)


def plot_best_bar(
    ax: plt.Axes,
    runs: list[tuple[str, dict[str, Any]]],
    key: str = "best_val_accuracy",
    percent: bool = True,
) -> None:
    names = [DISPLAY_NAMES.get(name, name) for name, _ in runs]
    values = [result[key] for _, result in runs]
    bars = ax.bar(names, values, color="#4C78A8")
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylabel("Validation accuracy" if key == "best_val_accuracy" else "Best epoch")
    ax.tick_params(axis="x", rotation=25)
    for bar, value in zip(bars, values):
        label = f"{value * 100:.1f}%" if percent else f"{value:.0f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylim(0, max(values) * 1.12 if key == "best_val_accuracy" else max(values) * 1.15)


def make_comparison_figure(
    study: str,
    output_name: str,
    title: str,
    runs: list[tuple[str, dict[str, Any]]] | None = None,
) -> None:
    runs = runs if runs is not None else load_study(study)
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


def make_architecture_figure() -> None:
    runs = load_study("architecture")
    if not runs:
        return
    make_comparison_figure(
        "architecture",
        "classifier_comparison.png",
        "Classifier / architecture comparison (validation set, 20 epochs)",
        runs,
    )
    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "architecture.csv",
        rows,
        ["run", "hidden_sizes", "params", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
    )


def activation_runs() -> list[tuple[str, dict[str, Any]]]:
    """Combine tanh/sigmoid runs with the identical ReLU run from architecture."""
    runs = load_study("activation")
    relu = load_result("architecture", "mlp_256")
    if relu is not None:
        runs = [("relu", relu)] + runs
    return runs


def make_activation_figure() -> None:
    runs = activation_runs()
    if not runs:
        return
    make_comparison_figure(
        "activation",
        "activation_comparison.png",
        "Activation function comparison (MLP 256, validation set, 20 epochs)",
        runs,
    )
    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "activation.csv",
        rows,
        ["run", "activation", "params", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
    )


def make_optimizer_figures() -> None:
    pilot = load_study("optimizer_pilot")
    if pilot:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        optimizer_names = [
            "sgd",
            "momentum",
            "nesterov",
            "rmsprop",
            "adam",
            "adagrad",
            "adamax",
        ]
        for opt in optimizer_names:
            opt_runs = [(name, result) for name, result in pilot if name.startswith(opt + "_")]
            if not opt_runs:
                continue
            _, best_result = max(opt_runs, key=lambda item: item[1]["best_val_accuracy"])
            history = best_result["history"]
            axes[0].plot(
                [h["epoch"] for h in history],
                [h["val_accuracy"] for h in history],
                label=f"{DISPLAY_NAMES.get(opt, opt)} lr={best_result['config']['lr']}",
                linewidth=1.8,
            )
        axes[0].set_title("Best learning rate per optimizer (10-epoch pilot)")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Validation accuracy")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        best_accs = []
        labels = []
        for opt in optimizer_names:
            opt_runs = [(name, result) for name, result in pilot if name.startswith(opt + "_")]
            if not opt_runs:
                continue
            _, best_result = max(opt_runs, key=lambda item: item[1]["best_val_accuracy"])
            best_accs.append(best_result["best_val_accuracy"])
            labels.append(
                f"{DISPLAY_NAMES.get(opt, opt)}\nlr={best_result['config']['lr']}"
            )
        bars = axes[1].bar(labels, best_accs, color="#4C78A8")
        for bar, value in zip(bars, best_accs):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        axes[1].set_ylim(0, max(best_accs) * 1.12)
        axes[1].set_title("Best pilot validation accuracy")
        axes[1].tick_params(axis="x", rotation=25)
        axes[1].grid(True, axis="y", alpha=0.3)
        fig.suptitle("Learning-rate pilot for optimizers (MLP 256, validation set)")
        fig.tight_layout()
        FIGURE_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIGURE_DIR / "optimizer_lr_pilot.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

        rows = summary_rows(pilot)
        save_csv(
            TABLE_DIR / "optimizer_pilot.csv",
            rows,
            ["run", "optimizer", "lr", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        )

    comparison = load_study("optimizer_comparison")
    if comparison:
        make_comparison_figure(
            "optimizer_comparison",
            "optimizer_comparison.png",
            "Optimizer comparison (MLP 256, tuned learning rate, 20 epochs)",
            comparison,
        )
        rows = summary_rows(comparison)
        save_csv(
            TABLE_DIR / "optimizer_comparison.csv",
            rows,
            ["run", "optimizer", "lr", "momentum", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
        )


def make_regularization_figure() -> None:
    runs = load_study("regularization")
    if not runs:
        return
    result_by_name = dict(runs)
    dropout_runs = [(n, r) for n, r in runs if n.startswith("dropout_")]
    wd_labels = {
        "0": "wd_0.0",
        "1e-4": "dropout_0.0",
        "1e-3": "wd_1e-3",
        "1e-2": "wd_1e-2",
    }
    wd_runs = [
        (label, result_by_name[name])
        for label, name in wd_labels.items()
        if name in result_by_name
    ]
    l1_labels = {
        "0": "dropout_0.0",
        "1e-5": "l1_1e-5",
        "1e-4": "l1_1e-4",
        "1e-3": "l1_1e-3",
    }
    l1_runs = [
        (label, result_by_name[name])
        for label, name in l1_labels.items()
        if name in result_by_name
    ]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    for ax, group, title, xlabel in [
        (axes[0], dropout_runs, "Dropout (weight decay = 1e-4)", "Dropout probability"),
        (axes[1], wd_runs, "L2 weight decay (dropout = 0)", "Weight decay"),
        (axes[2], l1_runs, "L1 sparse regularization (dropout = 0)", "L1 strength"),
    ]:
        labels = []
        values = []
        for name, result in group:
            labels.append(name.split("_", 1)[1] if name.startswith(("dropout_", "wd_")) else name)
            values.append(result["best_val_accuracy"])
        bars = ax.bar(labels, values, color="#4C78A8")
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value * 100:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Best validation accuracy")
        ax.set_ylim(0, max(values) * 1.15)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Regularization study (MLP 512, 20 epochs, validation set)")
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "regularization.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "regularization.csv",
        rows,
        [
            "run",
            "dropout",
            "weight_decay",
            "l1_weight_decay",
            "best_epoch",
            "val_accuracy",
            "val_loss",
            "train_time_sec",
        ],
    )

def augmentation_runs() -> list[tuple[str, dict[str, Any]]]:
    """Combine augmentation runs with matching no-augmentation baselines."""
    runs: list[tuple[str, dict[str, Any]]] = []
    base = load_result("architecture", "mlp_512")
    if base is not None:
        runs.append(("no_augment_d0", base))
    dropout = load_result("regularization", "dropout_0.3")
    if dropout is not None:
        runs.append(("no_augment_d03", dropout))
    runs.extend(load_study("augmentation"))
    return runs


def make_augmentation_figure() -> None:
    runs = augmentation_runs()
    if not runs:
        return
    make_comparison_figure(
        "augmentation",
        "augmentation.png",
        "Augmentation / regularization / schedule study (MLP 512, 20 epochs)",
        runs,
    )
    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "augmentation.csv",
        rows,
        [
            "run",
            "augment",
            "dropout",
            "weight_decay",
            "lr_schedule",
            "best_epoch",
            "val_accuracy",
            "val_loss",
            "train_time_sec",
        ],
    )


def schedule_runs() -> list[tuple[str, dict[str, Any]]]:
    """Combine the follow-up schedule ablation with matching baselines."""
    sources = [
        ("no_aug_const", "architecture", "mlp_512"),
        ("no_aug_cosine", "schedule", "no_augment_d0_cosine"),
        ("aug_const", "augmentation", "flip_shift4_d0"),
        ("aug_d0_cosine", "schedule", "flip_shift4_d0_cosine"),
        ("aug_d02_cosine", "schedule", "flip_shift4_d02_cosine"),
        ("aug_d03_cosine", "augmentation", "flip_shift4_d03_cosine"),
    ]
    runs = []
    for label, study, name in sources:
        result = load_result(study, name)
        if result is not None:
            runs.append((label, result))
    return runs


def make_schedule_figure() -> None:
    runs = schedule_runs()
    if not runs:
        return
    make_comparison_figure(
        "schedule",
        "schedule_ablation.png",
        "Cosine schedule and dropout ablation (MLP 512, flip+shift, 20 epochs)",
        runs,
    )
    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "schedule_ablation.csv",
        rows,
        [
            "run",
            "augment",
            "dropout",
            "weight_decay",
            "lr_schedule",
            "best_epoch",
            "val_accuracy",
            "val_loss",
            "train_time_sec",
        ],
    )


def make_loss_figure() -> None:
    runs = load_study("loss")
    if not runs:
        return
    make_comparison_figure(
        "loss",
        "loss_comparison.png",
        "Loss function comparison (MLP 256, 20 epochs, validation set)",
        runs,
    )
    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "loss.csv",
        rows,
        ["run", "loss", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
    )


def make_batch_size_figure() -> None:
    runs = load_study("batch_size")
    if not runs:
        return
    make_comparison_figure(
        "batch_size",
        "batch_size_comparison.png",
        "Batch size: full-batch GD vs mini-batch GD vs online GD (MLP 256)",
        runs,
    )
    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "batch_size.csv",
        rows,
        [
            "run",
            "batch_size",
            "epochs",
            "epochs_run",
            "lr",
            "best_epoch",
            "val_accuracy",
            "val_loss",
            "train_time_sec",
        ],
    )


def make_normalization_figure() -> None:
    runs = load_study("normalization")
    if not runs:
        return
    make_comparison_figure(
        "normalization",
        "normalization_comparison.png",
        "Input normalization comparison (MLP 256, 20 epochs, validation set)",
        runs,
    )
    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "normalization.csv",
        rows,
        ["run", "normalization", "best_epoch", "val_accuracy", "val_loss", "train_time_sec"],
    )


def make_early_stopping_figure() -> None:
    runs = load_study("early_stopping")
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, result in runs:
        history = result["history"]
        epochs = [h["epoch"] for h in history]
        axes[0].plot(
            epochs,
            [h["val_accuracy"] for h in history],
            label=DISPLAY_NAMES.get(name, name),
            linewidth=1.8,
        )
        # Mark the best checkpoint and the final/early-stop epoch.
        best_epoch = result["best_epoch"]
        axes[0].axvline(
            result["epochs_run"],
            linestyle="--",
            alpha=0.4,
        )
    axes[0].set_title("Validation accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    labels = [DISPLAY_NAMES.get(name, name) for name, _ in runs]
    times = [result["train_time_sec"] for _, result in runs]
    accs = [result["best_val_accuracy"] for _, result in runs]
    epochs_run = [result["epochs_run"] for _, result in runs]
    bars = axes[1].bar(labels, times, color="#4C78A8")
    for bar, value, acc, ep in zip(bars, times, accs, epochs_run):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.1f}s\n{ep} ep\nacc={acc * 100:.1f}%",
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

    rows = summary_rows(runs)
    save_csv(
        TABLE_DIR / "early_stopping.csv",
        rows,
        [
            "run",
            "early_stop_patience",
            "epochs",
            "epochs_run",
            "early_stopped",
            "best_epoch",
            "val_accuracy",
            "val_loss",
            "train_time_sec",
        ],
    )


def make_final_outputs() -> None:
    final_result_path = RESULTS / "final" / "final.json"
    checkpoint_path = ROOT / "checkpoints" / "final_model.npz"
    if not final_result_path.exists() or not checkpoint_path.exists():
        print("Final result/checkpoint not found; skipping final figures.")
        return
    with final_result_path.open("r", encoding="utf-8") as f:
        result = json.load(f)

    (TABLE_DIR).mkdir(parents=True, exist_ok=True)
    save_csv(
        TABLE_DIR / "final.csv",
        [
            {
                "hidden_sizes": "-".join(map(str, result["config"]["hidden_sizes"])),
                "activation": result["config"]["activation"],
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
                "test_accuracy": round(result.get("test_accuracy", float("nan")), 4),
                "test_loss": round(result.get("test_loss", float("nan")), 4),
                "train_time_sec": round(result["train_time_sec"], 1),
            }
        ],
        [
            "hidden_sizes",
            "activation",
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

    # Training curves.
    history = result["history"]
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Validation loss")
    axes[0].axvline(result["best_epoch"], color="gray", linestyle="--", alpha=0.6, label="Best epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].plot(epochs, [h["train_accuracy"] for h in history], label="Train accuracy")
    axes[1].plot(epochs, [h["val_accuracy"] for h in history], label="Validation accuracy")
    axes[1].axvline(result["best_epoch"], color="gray", linestyle="--", alpha=0.6, label="Best epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle(
        f"Final model: val acc={result['best_val_accuracy']:.4f}, "
        f"test acc={result.get('test_accuracy', float('nan')):.4f}"
    )
    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "final_training_curves.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Rebuild model and evaluate test set for confusion matrix / samples.
    state, config = load_checkpoint(checkpoint_path)
    model = MLP(
        in_features=3072,
        hidden_sizes=config["hidden_sizes"],
        num_classes=10,
        activation=config["activation"],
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
    analysis = {
        "accuracy": accuracy,
        "per_class_accuracy": {
            CLASS_NAMES[i]: float(per_class_accuracy[i]) for i in range(10)
        },
        "confusion_matrix": confusion.tolist(),
        "num_test_samples": int(len(labels)),
    }
    with (RESULTS / "final" / "final_test_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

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

    # Sample predictions grid.
    rng = np.random.default_rng(123)
    chosen = rng.choice(len(labels), size=16, replace=False)
    mean, std = data["mean"], data["std"]
    images = (
        data["x_test"][chosen].reshape(-1, 3, 32, 32) * std[None, :, None, None]
        + mean[None, :, None, None]
    )
    images = np.transpose(images, (0, 2, 3, 1)) / 255.0
    images = np.clip(images, 0.0, 1.0)
    fig, axes = plt.subplots(4, 4, figsize=(8, 8.4))
    for ax, image, true_label, pred_label in zip(
        axes.flat, images, labels[chosen], predictions[chosen]
    ):
        ax.imshow(image)
        correct = int(true_label) == int(pred_label)
        ax.set_title(
            f"true: {CLASS_NAMES[int(true_label)]}\npred: {CLASS_NAMES[int(pred_label)]}",
            color="green" if correct else "red",
            fontsize=8,
        )
        ax.axis("off")
    fig.suptitle("Sample test predictions")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "final_sample_predictions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Final test accuracy: {accuracy:.4%}")


def main() -> None:
    make_architecture_figure()
    make_activation_figure()
    make_optimizer_figures()
    make_regularization_figure()
    make_augmentation_figure()
    make_schedule_figure()
    make_loss_figure()
    make_batch_size_figure()
    make_normalization_figure()
    make_early_stopping_figure()
    make_final_outputs()

    for study in [
        "architecture",
        "activation",
        "optimizer_pilot",
        "optimizer_comparison",
        "regularization",
        "augmentation",
        "schedule",
        "loss",
        "batch_size",
        "normalization",
        "early_stopping",
    ]:
        if study == "activation":
            runs = activation_runs()
        elif study == "augmentation":
            runs = augmentation_runs()
        elif study == "schedule":
            runs = schedule_runs()
        else:
            runs = load_study(study)
        if not runs:
            continue
        print(f"\n== {study} ==")
        for row in summary_rows(runs):
            print(
                f"{row['run']:>22} | params={row['params']:>9,} | "
                f"best_ep={row['best_epoch']:>3} | "
                f"val_acc={row['val_accuracy']:.4f} | val_loss={row['val_loss']:.4f} | "
                f"time={row['train_time_sec']}s"
            )


if __name__ == "__main__":
    main()
