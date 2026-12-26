"""Neural network layers implemented from scratch with NumPy."""

from __future__ import annotations

import numpy as np


class Linear:
    """Fully connected layer: y = x @ W + b."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator,
        init: str = "he",
        dtype: np.dtype = np.float32,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.dtype = np.dtype(dtype)

        if init == "he":
            scale = np.sqrt(2.0 / in_features)
        elif init == "xavier":
            scale = np.sqrt(1.0 / in_features)
        else:
            raise ValueError(f"Unknown init '{init}', expected 'he' or 'xavier'")

        self.W = rng.normal(0.0, scale, size=(in_features, out_features)).astype(
            self.dtype
        )
        self.b = np.zeros(out_features, dtype=self.dtype)
        self.dW: np.ndarray | None = None
        self.db: np.ndarray | None = None
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("Linear.backward called before forward")
        x = self._x
        self.dW = x.T @ dout
        self.db = dout.sum(axis=0)
        dx = dout @ self.W.T
        self._x = None
        return dx


class ReLU:
    def __init__(self) -> None:
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return np.maximum(x, 0.0, dtype=x.dtype)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("ReLU.backward called before forward")
        dx = dout * self._mask
        self._mask = None
        return dx


class Tanh:
    def __init__(self) -> None:
        self._out: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = np.tanh(x)
        return self._out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._out is None:
            raise RuntimeError("Tanh.backward called before forward")
        dx = dout * (1.0 - self._out * self._out)
        self._out = None
        return dx


class Sigmoid:
    def __init__(self) -> None:
        self._out: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Numerically stable logistic function.
        x_clip = np.clip(x, -60.0, 60.0)
        self._out = 1.0 / (1.0 + np.exp(-x_clip))
        return self._out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._out is None:
            raise RuntimeError("Sigmoid.backward called before forward")
        dx = dout * self._out * (1.0 - self._out)
        self._out = None
        return dx


class Dropout:
    """Inverted dropout."""

    def __init__(self, p: float, rng: np.random.Generator) -> None:
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout probability must be in [0, 1), got {p}")
        self.p = float(p)
        self.rng = rng
        self._mask: np.ndarray | None = None
        self.training = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        keep = 1.0 - self.p
        self._mask = (self.rng.random(x.shape) < keep).astype(x.dtype) / keep
        return x * self._mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._mask is None or not self.training:
            return dout
        dx = dout * self._mask
        self._mask = None
        return dx


def make_activation(name: str):
    name = name.lower()
    if name == "relu":
        return ReLU()
    if name == "tanh":
        return Tanh()
    if name == "sigmoid":
        return Sigmoid()
    raise ValueError(f"Unknown activation '{name}', expected relu/tanh/sigmoid")
