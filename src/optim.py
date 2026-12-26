"""First-order optimizers implemented from scratch with NumPy."""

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

    def zero_grad(self) -> None:  # gradients live in layers; kept for API parity
        pass

    def state_dict(self) -> dict[str, int]:
        return {"t": self.t}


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
        nesterov: bool = False,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.velocities = [np.zeros_like(p) for p in self.params]

    @property
    def name(self) -> str:  # type: ignore[override]
        return "nesterov" if self.nesterov else "momentum"

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        mu = self.momentum
        for p, g, v in zip(self.params, grads, self.velocities):
            v *= mu
            v += g
            if self.nesterov:
                p -= self.lr * (g + mu * v)
            else:
                p -= self.lr * v


class RMSprop(Optimizer):
    name = "rmsprop"

    def __init__(
        self,
        params: Sequence[np.ndarray],
        lr: float,
        decay: float = 0.99,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        self.decay = float(decay)
        self.eps = float(eps)
        self.squares = [np.zeros_like(p) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        for p, g, s in zip(self.params, grads, self.squares):
            s *= self.decay
            s += (1.0 - self.decay) * (g * g)
            p -= self.lr * g / (np.sqrt(s) + self.eps)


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


class Adagrad(Optimizer):
    name = "adagrad"

    def __init__(
        self,
        params: Sequence[np.ndarray],
        lr: float,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(params, lr)
        self.eps = float(eps)
        self.accum = [np.zeros_like(p) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        for p, g, acc in zip(self.params, grads, self.accum):
            acc += g * g
            p -= self.lr * g / (np.sqrt(acc) + self.eps)


class Adamax(Optimizer):
    name = "adamax"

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
        self.u = [np.zeros_like(p) for p in self.params]

    def step(self, grads: Sequence[np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for p, g, m, u in zip(self.params, grads, self.m, self.u):
            m *= b1
            m += (1.0 - b1) * g
            np.maximum(b2 * u, np.abs(g), out=u)
            m_hat = m / (1.0 - b1**self.t)
            p -= self.lr * m_hat / (u + self.eps)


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
        return Momentum(params, lr=lr, momentum=momentum, nesterov=False)
    if key == "nesterov":
        return Momentum(params, lr=lr, momentum=momentum, nesterov=True)
    if key == "rmsprop":
        return RMSprop(params, lr=lr)
    if key == "adam":
        return Adam(params, lr=lr)
    if key == "adagrad":
        return Adagrad(params, lr=lr)
    if key == "adamax":
        return Adamax(params, lr=lr)
    raise ValueError(
        "Unknown optimizer "
        f"'{name}', expected sgd/momentum/nesterov/rmsprop/adam/adagrad/adamax"
    )
