"""Gradient checks and unit tests for the NumPy implementation."""

from __future__ import annotations

import numpy as np
import pytest

from src.data import augment_batch
from src.losses import compute_loss, softmax_cross_entropy
from src.model import MLP
from src.optim import Adagrad, Adam, Adamax, Momentum, RMSprop, SGD


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(1e-8, float(np.linalg.norm(a)) + float(np.linalg.norm(b)))
    return float(np.linalg.norm(a - b) / denom)


def test_softmax_cross_entropy_gradient() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 7))
    targets = rng.integers(0, 7, size=5)
    loss, grad = softmax_cross_entropy(logits, targets)

    numeric = np.zeros_like(logits)
    eps = 1e-6
    for i in range(logits.shape[0]):
        for j in range(logits.shape[1]):
            plus = logits.copy()
            minus = logits.copy()
            plus[i, j] += eps
            minus[i, j] -= eps
            lp, _ = softmax_cross_entropy(plus, targets)
            lm, _ = softmax_cross_entropy(minus, targets)
            numeric[i, j] = (lp - lm) / (2 * eps)

    assert loss > 0
    assert relative_error(grad, numeric) < 1e-6


@pytest.mark.parametrize("loss_name", ["mse", "hinge"])
def test_alternative_loss_gradients(loss_name: str) -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(5, 4))
    targets = rng.integers(0, 4, size=5)
    loss, grad = compute_loss(logits, targets, loss_name)

    numeric = np.zeros_like(logits)
    eps = 1e-6
    for i in range(logits.shape[0]):
        for j in range(logits.shape[1]):
            plus = logits.copy()
            minus = logits.copy()
            plus[i, j] += eps
            minus[i, j] -= eps
            lp, _ = compute_loss(plus, targets, loss_name)
            lm, _ = compute_loss(minus, targets, loss_name)
            numeric[i, j] = (lp - lm) / (2 * eps)
    assert np.isfinite(loss)
    assert relative_error(grad, numeric) < 1e-6


@pytest.mark.parametrize("loss_name", ["mse", "hinge"])
def test_mlp_alternative_loss_and_l1_gradient(loss_name: str) -> None:
    rng = np.random.default_rng(11)
    model = MLP(
        in_features=12,
        hidden_sizes=[7, 5],
        num_classes=4,
        activation="tanh",
        seed=5,
        weight_decay=0.03,
        l1_weight_decay=0.01,
        loss=loss_name,
        dtype=np.float64,
    )
    x = rng.normal(size=(5, 12))
    y = rng.integers(0, 4, size=5)
    loss, _, grads = model.loss_and_grad(x, y, training=False)
    analytic = np.concatenate([g.ravel() for g in grads])

    numeric = []
    eps = 1e-5
    for param in model.parameters():
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + eps
            loss_plus, _, _ = model.loss_and_grad(x, y, training=False)
            param[idx] = original - eps
            loss_minus, _, _ = model.loss_and_grad(x, y, training=False)
            param[idx] = original
            numeric.append((loss_plus - loss_minus) / (2 * eps))
    numeric_array = np.asarray(numeric, dtype=np.float64)
    assert np.isfinite(loss)
    assert relative_error(analytic, numeric_array) < 1e-6


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
@pytest.mark.parametrize("hidden_sizes", [[], [6], [7, 5]])
def test_mlp_gradient(activation: str, hidden_sizes: list[int]) -> None:
    rng = np.random.default_rng(42)
    model = MLP(
        in_features=12,
        hidden_sizes=hidden_sizes,
        num_classes=4,
        activation=activation,
        seed=3,
        weight_decay=0.03,
        dtype=np.float64,
    )
    x = rng.normal(size=(5, 12))
    y = rng.integers(0, 4, size=5)

    loss, _, grads = model.loss_and_grad(x, y, training=False)
    analytic = np.concatenate([g.ravel() for g in grads])

    numeric = []
    eps = 1e-5
    params = model.parameters()
    with np.errstate(over="ignore", invalid="ignore"):
        for param in params:
            for idx in np.ndindex(param.shape):
                original = param[idx]
                param[idx] = original + eps
                loss_plus, _, _ = model.loss_and_grad(x, y, training=False)
                param[idx] = original - eps
                loss_minus, _, _ = model.loss_and_grad(x, y, training=False)
                param[idx] = original
                numeric.append((loss_plus - loss_minus) / (2 * eps))

    numeric_array = np.asarray(numeric, dtype=np.float64)
    assert np.isfinite(loss)
    assert relative_error(analytic, numeric_array) < 1e-6


def test_mlp_dropout_is_stochastic_in_train_mode_only() -> None:
    rng = np.random.default_rng(1)
    model = MLP(
        in_features=8,
        hidden_sizes=[16],
        num_classes=3,
        activation="relu",
        dropout=0.5,
        seed=7,
        dtype=np.float64,
    )
    x = rng.normal(size=(4, 8))
    train_a = model.forward(x, training=True)
    train_b = model.forward(x, training=True)
    eval_a = model.forward(x, training=False)
    eval_b = model.forward(x, training=False)
    assert not np.allclose(train_a, train_b) or not np.allclose(train_b, model.forward(x, training=True))
    np.testing.assert_allclose(eval_a, eval_b, rtol=0, atol=0)


def test_optimizers_reduce_quadratic() -> None:
    optimizers = [
        lambda params, lr: SGD(params, lr=lr),
        lambda params, lr: Momentum(params, lr=lr, nesterov=False),
        lambda params, lr: Momentum(params, lr=lr, nesterov=True),
        lambda params, lr: RMSprop(params, lr=lr),
        lambda params, lr: Adam(params, lr=lr),
        lambda params, lr: Adagrad(params, lr=lr),
        lambda params, lr: Adamax(params, lr=lr),
    ]
    for make_opt in optimizers:
        target = np.array([1.5, -2.0], dtype=np.float64)
        param = np.zeros(2, dtype=np.float64)
        opt = make_opt([param], 0.05)
        if type(opt) in (RMSprop, Adam, Adamax):
            opt.lr = 0.1
        if type(opt) is Adagrad:
            opt.lr = 0.5
        initial = float(np.sum((param - target) ** 2))
        for _ in range(200):
            grad = 2.0 * (param - target)
            opt.step([grad])
        final = float(np.sum((param - target) ** 2))
        assert final < initial * 1e-2


def test_augment_batch_matches_reference_loop() -> None:
    x = np.random.default_rng(0).normal(size=(5, 3072)).astype(np.float32)
    actual = augment_batch(x, np.random.default_rng(4), hflip=True, max_shift=4)

    rng = np.random.default_rng(4)
    b = len(x)
    images = x.reshape(b, 3, 32, 32).copy()
    flip_mask = rng.random(b) < 0.5
    images[flip_mask] = images[flip_mask, :, :, ::-1]
    padded = np.pad(images, ((0, 0), (0, 0), (4, 4), (4, 4)))
    shifts = rng.integers(-4, 5, size=(b, 2))
    expected = np.empty_like(images)
    for i in range(b):
        dy, dx = int(shifts[i, 0]), int(shifts[i, 1])
        y0, x0 = 4 + dy, 4 + dx
        expected[i] = padded[i, :, y0 : y0 + 32, x0 : x0 + 32]
    expected = expected.reshape(b, -1)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)


def test_state_dict_roundtrip() -> None:
    model = MLP(in_features=10, hidden_sizes=[8, 4], num_classes=3, seed=0)
    x = np.random.default_rng(0).normal(size=(2, 10)).astype(np.float32)
    before = model.forward(x, training=False)

    clone = MLP(in_features=10, hidden_sizes=[8, 4], num_classes=3, seed=99)
    clone.load_state_dict(model.state_dict())
    after = clone.forward(x, training=False)
    np.testing.assert_allclose(before, after, rtol=0, atol=0)
