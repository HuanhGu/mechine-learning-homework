"""Matplotlib plotting helpers used by scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import expected_calibration_error


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    path: str | Path,
    title: str = "Confusion matrix",
) -> None:
    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(8.2, 7.0))
    image = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(np.arange(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(class_names)), class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    threshold = 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = normalized[i, j]
            color = "white" if value >= threshold else "black"
            ax.text(
                j,
                i,
                f"{value * 100:.0f}%",
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized rate")
    _save(fig, path)


def save_per_class_accuracy(
    accuracies: Sequence[float],
    class_names: Sequence[str],
    path: str | Path,
    title: str = "Per-class accuracy",
) -> None:
    accuracies = np.asarray(accuracies)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    bars = ax.bar(class_names, accuracies * 100.0, color="#4C72B0")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    _save(fig, path)


def _reliability_bins(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-width reliability bins; weights are the bin sample fractions."""
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, weights = [], [], []
    for i in range(n_bins):
        if i == 0:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            mask = (confidence > edges[i]) & (confidence <= edges[i + 1])
        if not mask.any():
            continue
        xs.append(float(confidence[mask].mean()))
        ys.append(float(correct[mask].mean()))
        weights.append(float(mask.mean()))
    return np.asarray(xs), np.asarray(ys), np.asarray(weights)


def save_calibration(
    probs: np.ndarray,
    labels: np.ndarray,
    scaled_probs: np.ndarray,
    path: str | Path,
    title: str = "Calibration",
    n_bins: int = 10,
) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name, current, color in [
        ("Uncalibrated", probs, "#C44E52"),
        ("Temperature scaled", scaled_probs, "#55A868"),
    ]:
        xs, ys, weights = _reliability_bins(current, labels, n_bins)
        ece = expected_calibration_error(current, labels)
        ax.plot(xs, ys, linewidth=1.2, color=color, alpha=0.65)
        ax.scatter(
            xs,
            ys,
            s=25.0 + weights * 500.0,
            color=color,
            edgecolors="white",
            linewidths=0.6,
            label=f"{name} (ECE={ece:.3f}; marker ~ bin mass)",
            zorder=3,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, path)


def save_misclassified(
    images_uint8: np.ndarray,
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    confidences: np.ndarray,
    class_names: Sequence[str],
    path: str | Path,
    n: int = 12,
    title: str = "Most confident misclassifications",
) -> None:
    count = min(n, len(images_uint8))
    if count == 0:
        return
    cols = 4
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, range(count)):
        image = np.asarray(images_uint8[i]).transpose(1, 2, 0)
        ax.imshow(image)
        ax.set_title(
            f"True: {class_names[int(true_labels[i])]}\n"
            f"Pred: {class_names[int(predicted_labels[i])]} "
            f"({confidences[i] * 100:.1f}%)",
            fontsize=8,
            color="#9B1C1C",
        )
    fig.suptitle(title, fontsize=11)
    _save(fig, path)


def save_training_curves(
    histories: Mapping[str, Sequence[Mapping[str, float]]],
    path: str | Path,
    title: str,
    metric: str = "val_accuracy",
    ylabel: str = "Validation accuracy",
    percent: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for name, history in histories.items():
        epochs = [entry["epoch"] for entry in history]
        values = np.asarray([entry[metric] for entry in history], dtype=float)
        if percent:
            values = values * 100.0
        best_idx = int(values.argmax() if percent else values.argmin())
        best_value = (
            f"{values[best_idx]:.2f}%" if percent else f"{values[best_idx]:.2f}"
        )
        ax.plot(
            epochs,
            values,
            label=f"{name} (best {best_value})",
            linewidth=1.6,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, path)


def save_bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    path: str | Path,
    title: str,
    ylabel: str,
    errors: Sequence[float] | None = None,
    percent: bool = True,
    value_format: str = "{:.2f}",
    highlight_index: int | None = None,
    figsize: tuple[float, float] = (7.8, 4.4),
) -> None:
    values = np.asarray(values, dtype=float)
    if percent:
        values = values * 100.0
    if errors is not None:
        errors = np.asarray(errors, dtype=float) * (100.0 if percent else 1.0)
    colors = ["#4C72B0"] * len(values)
    if highlight_index is not None and 0 <= highlight_index < len(values):
        colors[highlight_index] = "#55A868"
    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(
        labels,
        values,
        yerr=errors,
        capsize=4 if errors is not None else 0,
        color=colors,
    )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.bar_label(bars, labels=[value_format.format(v) for v in values], padding=2, fontsize=8)
    if percent:
        low = min(0.0, float(values.min()) * 1.1 - 2.0)
        high = max(float(values.max()) * 1.15 + 2.0, 10.0)
        ax.set_ylim(low, high)
    else:
        low = min(0.0, float(values.min()) * 1.1 - 0.1)
        high = float(values.max()) * 1.15 + 1e-9
        ax.set_ylim(low, high)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    _save(fig, path)
