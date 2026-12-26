"""Loss functions implemented with NumPy."""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def softmax_cross_entropy(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Mean softmax cross-entropy loss and its gradient w.r.t. logits."""
    n = logits.shape[0]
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
    # dL/dp = diff / n; softmax Jacobian: dp/dz = p (I - 1 p^T)
    dlogits = probs * (
        diff / n - np.sum(diff * probs, axis=1, keepdims=True) / n
    )
    return loss, dlogits.astype(logits.dtype, copy=False)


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
    raise ValueError(f"Unknown loss '{loss_name}', expected cross_entropy/mse")
