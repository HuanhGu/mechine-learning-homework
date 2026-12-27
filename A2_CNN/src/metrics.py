"""Evaluation metrics, confusion matrix, calibration and temperature scaling."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASS_NAMES, NUM_CLASSES


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)), 1)
    return cm


def per_class_accuracy(cm: np.ndarray) -> list[float]:
    totals = cm.sum(axis=1)
    diag = np.diag(cm)
    return [
        float(diag[i] / totals[i]) if totals[i] > 0 else 0.0
        for i in range(len(totals))
    ]


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == 0:
            mask = (confidence >= edges[i]) & (confidence <= edges[i + 1])
        else:
            mask = (confidence > edges[i]) & (confidence <= edges[i + 1])
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def negative_log_likelihood(probs: np.ndarray, labels: np.ndarray) -> float:
    picked = probs[np.arange(len(labels)), labels]
    return float(-np.log(np.clip(picked, 1e-12, 1.0)).mean())


def _evaluate_probs(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    preds = probs.argmax(axis=1)
    cm = confusion_matrix(labels, preds)
    nll = negative_log_likelihood(probs, labels)
    return {
        "accuracy": float((preds == labels).mean()),
        "loss": nll,
        "nll": nll,
        "per_class_accuracy": per_class_accuracy(cm),
        "confusion_matrix": cm.tolist(),
        "ece": expected_calibration_error(probs, labels),
        "predicted_labels": preds,
        "probabilities": probs,
    }


def evaluate_logits(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Compute accuracy, NLL, confusion matrix, per-class accuracy and ECE."""
    logits = np.asarray(logits, dtype=np.float64)
    return _evaluate_probs(softmax_np(logits), labels)


def evaluate_probs(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """Same metrics as evaluate_logits, starting from class probabilities."""
    return _evaluate_probs(probs, labels)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit a scalar temperature on validation logits by minimizing NLL."""
    logits_t = torch.as_tensor(logits, dtype=torch.float64)
    labels_t = torch.as_tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_t).clamp(0.05, 20.0)
        loss = F.cross_entropy(logits_t / temperature, labels_t)
        loss.backward()
        return loss

    for _ in range(3):
        optimizer.step(closure)
    return float(torch.exp(log_t).clamp(0.05, 20.0).item())


def detailed_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """JSON-friendly detailed metrics at temperature T=1."""
    metrics = evaluate_logits(logits, labels)
    metrics.pop("predicted_labels", None)
    metrics.pop("probabilities", None)
    metrics["class_names"] = CLASS_NAMES
    return metrics


def detailed_metrics_from_probs(probs: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    metrics = evaluate_probs(probs, labels)
    metrics.pop("predicted_labels", None)
    metrics.pop("probabilities", None)
    metrics["class_names"] = CLASS_NAMES
    return metrics
