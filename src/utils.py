"""Small I/O helpers shared by training and analysis scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(
    path: str | Path,
    model: Any,
    config: dict[str, Any],
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> None:
    """Save model weights and metadata in a single compressed .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        name: value for name, value in model.state_dict().items()
    }
    payload["__config__"] = np.array(json.dumps(to_jsonable(config)))
    if mean is not None:
        payload["__mean__"] = np.asarray(mean)
    if std is not None:
        payload["__std__"] = np.asarray(std)
    np.savez_compressed(path, **payload)


def load_checkpoint(
    path: str | Path,
    model: Any | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load weights and config. Optionally load weights into a model instance."""
    loaded = np.load(Path(path), allow_pickle=False)
    state = {
        key: loaded[key]
        for key in loaded.files
        if not key.startswith("__")
    }
    config = json.loads(str(loaded["__config__"].item()))
    if model is not None:
        model.load_state_dict(state)
    return state, config
