"""Loss functions implemented with NumPy."""

from __future__ import annotations

import numpy as np


def softmax_cross_entropy(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Mean softmax cross-entropy loss and gradient w.r.t. logits.

    Args:
        logits: array of shape (N, C).
        targets: integer array of shape (N,) with values in [0, C).
    Returns:
        loss: scalar float.
        dlogits: array of shape (N, C), d(loss)/d(logits).
    """
    n = logits.shape[0]
    # Subtract the row max for numerical stability.
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    sum_exp = exp.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)

    rows = np.arange(n)
    loss = -log_probs[rows, targets].mean()

    probs = exp / sum_exp
    dlogits = probs.copy()
    dlogits[rows, targets] -= 1.0
    dlogits /= n
    return float(loss), dlogits.astype(logits.dtype, copy=False)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def mse_softmax_loss(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Half mean-squared error between softmax probabilities and one-hot labels."""
    n = logits.shape[0]
    probs = softmax(logits)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), targets] = 1.0
    diff = probs - one_hot
    loss = 0.5 * float(np.sum(diff * diff)) / n
    # dL/dp = diff / n; Jacobian of softmax: dp/dz = p (I - 1 p^T)
    dlogits = probs * (diff / n - np.sum(diff * probs, axis=1, keepdims=True) / n)
    return loss, dlogits.astype(logits.dtype, copy=False)


def hinge_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    margin: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Multi-class linear SVM hinge loss: sum_{j != y} max(0, z_j - z_y + margin)."""
    n = logits.shape[0]
    rows = np.arange(n)
    correct_scores = logits[rows, targets][:, None]
    margins = logits - correct_scores + margin
    margins[rows, targets] = 0.0
    active = margins > 0.0
    loss = float(np.sum(margins * active)) / n

    dlogits = active.astype(logits.dtype) / n
    dlogits[rows, targets] = -np.sum(active, axis=1).astype(logits.dtype) / n
    return loss, dlogits


def compute_loss(
    logits: np.ndarray,
    targets: np.ndarray,
    loss_name: str = "cross_entropy",
) -> tuple[float, np.ndarray]:
    key = loss_name.lower()
    if key == "cross_entropy":
        return softmax_cross_entropy(logits, targets)
    if key == "mse":
        return mse_softmax_loss(logits, targets)
    if key == "hinge":
        return hinge_loss(logits, targets)
    raise ValueError(
        f"Unknown loss '{loss_name}', expected cross_entropy/mse/hinge"
    )


def accuracy(logits: np.ndarray, targets: np.ndarray) -> float:
    return float((logits.argmax(axis=1) == targets).mean())
