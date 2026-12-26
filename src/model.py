"""Multi-layer perceptron built from NumPy layers."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .layers import Dropout, Linear, make_activation
from .losses import compute_loss


class MLP:
    """Fully connected classifier: Linear -> Act -> [Dropout] -> ... -> Linear."""

    def __init__(
        self,
        in_features: int = 3072,
        hidden_sizes: tuple[int, ...] | list[int] = (512,),
        num_classes: int = 10,
        activation: str = "relu",
        dropout: float = 0.0,
        seed: int = 0,
        weight_decay: float = 0.0,
        loss: str = "cross_entropy",
        l1_weight_decay: float = 0.0,
        dtype: np.dtype = np.float32,
    ) -> None:
        self.in_features = int(in_features)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        self.num_classes = int(num_classes)
        self.activation = activation.lower()
        self.dropout = float(dropout)
        self.weight_decay = float(weight_decay)
        self.loss_name = str(loss).lower()
        self.l1_weight_decay = float(l1_weight_decay)
        self.dtype = np.dtype(dtype)
        if self.loss_name not in {"cross_entropy", "mse", "hinge"}:
            raise ValueError(f"Unknown loss '{loss}', expected cross_entropy/mse/hinge")
        self.rng = np.random.default_rng(seed)

        if self.activation not in {"relu", "tanh", "sigmoid"}:
            raise ValueError(f"Unknown activation '{activation}'")
        init = "he" if self.activation == "relu" else "xavier"

        self.layers: list[object] = []
        self.linear_layers: list[Linear] = []
        in_dim = self.in_features
        for hidden in self.hidden_sizes:
            layer = Linear(in_dim, hidden, self.rng, init=init, dtype=self.dtype)
            self.layers.append(layer)
            self.linear_layers.append(layer)
            self.layers.append(make_activation(self.activation))
            if self.dropout > 0.0:
                self.layers.append(Dropout(self.dropout, self.rng))
            in_dim = hidden
        out_layer = Linear(in_dim, self.num_classes, self.rng, init=init, dtype=self.dtype)
        self.layers.append(out_layer)
        self.linear_layers.append(out_layer)

    # ------------------------------------------------------------------ modes
    def set_training(self, training: bool) -> None:
        for layer in self.layers:
            if isinstance(layer, Dropout):
                layer.training = training

    def parameters(self) -> list[np.ndarray]:
        params: list[np.ndarray] = []
        for layer in self.linear_layers:
            params.extend([layer.W, layer.b])
        return params

    def named_parameters(self) -> list[tuple[str, np.ndarray]]:
        named = []
        for i, layer in enumerate(self.linear_layers):
            named.append((f"layer{i}.W", layer.W))
            named.append((f"layer{i}.b", layer.b))
        return named

    def gradients(self) -> list[np.ndarray]:
        grads: list[np.ndarray] = []
        for layer in self.linear_layers:
            if layer.dW is None or layer.db is None:
                raise RuntimeError("Gradients requested before backward pass")
            grads.extend([layer.dW, layer.db])
        return grads

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.parameters()))

    # --------------------------------------------------------- forward/backward
    def forward(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        self.set_training(training)
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, dout: np.ndarray) -> None:
        grad = dout
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def loss_and_grad(
        self,
        x: np.ndarray,
        y: np.ndarray,
        training: bool = True,
        weight_decay: float | None = None,
    ) -> tuple[float, np.ndarray, list[np.ndarray]]:
        """Compute total loss (data loss + L2), logits, and parameter gradients."""
        wd = self.weight_decay if weight_decay is None else float(weight_decay)
        l1 = self.l1_weight_decay
        logits = self.forward(x, training=training)
        data_loss, dlogits = compute_loss(logits, y, self.loss_name)
        self.backward(dlogits)

        loss = data_loss
        grads = self.gradients()
        if wd > 0.0 or l1 > 0.0:
            reg_loss = 0.0
            grad_index = 0
            for layer in self.linear_layers:
                if wd > 0.0:
                    reg_loss += 0.5 * wd * float(
                        np.sum(layer.W * layer.W, dtype=np.float64)
                    )
                    grads[grad_index] = grads[grad_index] + wd * layer.W
                if l1 > 0.0:
                    reg_loss += l1 * float(np.sum(np.abs(layer.W), dtype=np.float64))
                    grads[grad_index] = grads[grad_index] + l1 * np.sign(layer.W)
                grad_index += 2  # skip bias gradient
            loss += reg_loss
        self.set_training(False)
        return float(loss), logits, grads

    # ------------------------------------------------------------ evaluation
    def predict_logits(
        self,
        x: np.ndarray,
        batch_size: int = 512,
    ) -> np.ndarray:
        self.set_training(False)
        outputs = []
        for start in range(0, len(x), batch_size):
            outputs.append(self.forward(x[start : start + batch_size], training=False))
        return np.concatenate(outputs, axis=0)

    def evaluate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        batch_size: int = 512,
        weight_decay: float | None = None,
    ) -> dict[str, float]:
        """Return mean data loss and accuracy (L2 term excluded)."""
        wd = self.weight_decay if weight_decay is None else float(weight_decay)
        self.set_training(False)
        total_loss = 0.0
        total_correct = 0
        total = len(x)
        for start in range(0, total, batch_size):
            xb = x[start : start + batch_size]
            yb = y[start : start + batch_size]
            logits = self.forward(xb, training=False)
            loss, _ = compute_loss(logits, yb, self.loss_name)
            total_loss += loss * len(xb)
            total_correct += int((logits.argmax(axis=1) == yb).sum())
        return {
            "loss": total_loss / total,
            "accuracy": total_correct / total,
            "weight_decay": wd,
        }

    # --------------------------------------------------------------- weights
    def state_dict(self) -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {}
        for i, layer in enumerate(self.linear_layers):
            state[f"layer{i}.W"] = layer.W.copy()
            state[f"layer{i}.b"] = layer.b.copy()
        return state

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        for i, layer in enumerate(self.linear_layers):
            key_w = f"layer{i}.W"
            key_b = f"layer{i}.b"
            if key_w not in state or key_b not in state:
                raise KeyError(f"Missing parameters for layer {i}")
            layer.W = np.asarray(state[key_w], dtype=self.dtype).copy()
            layer.b = np.asarray(state[key_b], dtype=self.dtype).copy()

    def config(self) -> dict[str, object]:
        return {
            "in_features": self.in_features,
            "hidden_sizes": list(self.hidden_sizes),
            "num_classes": self.num_classes,
            "activation": self.activation,
            "dropout": self.dropout,
            "weight_decay": self.weight_decay,
            "loss": self.loss_name,
            "l1_weight_decay": self.l1_weight_decay,
        }


def iter_layer_shapes(model: MLP) -> Iterator[tuple[str, tuple[int, ...]]]:
    for name, param in model.named_parameters():
        yield name, tuple(param.shape)
