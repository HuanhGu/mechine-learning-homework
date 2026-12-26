"""Optimizers implemented from scratch with NumPy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class Optimizer:
    """Base class. Parameters are updated in place."""

    name = "base"

    def __init__(self, params: Sequence[np.ndarray], lr: float) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.t = 0

    def step(self, grads: Sequence[np.ndarray]) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    name = "sgd"

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        for p, g in zip(self.params, grads):
            p -= self.lr * g


class Momentum(Optimizer):
    name = "momentum"

    def __init__(
        self,
        params: Sequence[np.ndarray],
        lr: float,
        momentum: float = 0.9,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = float(momentum)
        self.velocities = [np.zeros_like(p) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        for p, g, v in zip(self.params, grads, self.velocities):
            v *= self.momentum
            v += g
            p -= self.lr * v


class Adam(Optimizer):
    name = "adam"

    def __init__(
        self,
        params: Sequence[np.ndarray],
        lr: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**self.t
        bc2 = 1.0 - b2**self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def make_optimizer(
    name: str,
    params: Sequence[np.ndarray],
    lr: float,
    momentum: float = 0.9,
) -> Optimizer:
    key = name.lower()
    if key == "sgd":
        return SGD(params, lr=lr)
    if key == "momentum":
        return Momentum(params, lr=lr, momentum=momentum)
    if key == "adam":
        return Adam(params, lr=lr)
    raise ValueError(f"Unknown optimizer '{name}', expected sgd/momentum/adam")
