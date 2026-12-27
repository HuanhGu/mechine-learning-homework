#!/usr/bin/env python3
"""Visualize first-layer kernels and feature maps for the kernel-size study.

Outputs:
  results/figures/kernel_filters.png
  results/figures/kernel_feature_maps_airplane.png
  results/figures/kernel_feature_maps_automobile.png
  results/kernel_visual_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES, load_cifar10, prepare_images
from src.models import build_model
from src.utils import save_json


def receptive_field(kernel_size: int, blocks_per_stage: int = 2, stages: int = 3) -> int:
    r, jump = 1, 1
    for _ in range(stages):
        for _ in range(blocks_per_stage):
            r += (kernel_size - 1) * jump
        r += 1 * jump  # 2x2 max-pooling
        jump *= 2
    return int(r)


def make_filter_tile(weights: np.ndarray, n_filters: int = 16, grid: int = 4) -> np.ndarray:
    """Normalize each RGB filter to [0, 1] and tile into one image."""
    filters = weights[:n_filters]
    flat = filters.reshape(n_filters, -1)
    low = flat.min(axis=1, keepdims=True)
    high = flat.max(axis=1, keepdims=True)
    span = np.maximum(high - low, 1e-8)
    normalized = ((flat - low) / span).reshape(filters.shape)
    k = filters.shape[-1]
    tile = np.zeros((grid * k, grid * k, 3), dtype=np.float32)
    for idx in range(min(n_filters, grid * grid)):
        row, col = divmod(idx, grid)
        channel_first = normalized[idx].transpose(1, 2, 0)
        tile[row * k : (row + 1) * k, col * k : (col + 1) * k] = channel_first
    return tile


def get_first_relu_maps(model: torch.nn.Module, x: torch.Tensor) -> np.ndarray:
    """Return the first ReLU feature maps for a batch (B, C, H, W)."""
    if not hasattr(model, "features"):
        raise TypeError("expected a SimpleCNN model with a features sequential")
    target = model.features[2]
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        captured["maps"] = output.detach()

    handle = target.register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        model(x)
    handle.remove()
    return captured["maps"].cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--figure-dir", default=str(ROOT / "results/figures"))
    parser.add_argument("--stats-output", default=str(ROOT / "results/kernel_visual_stats.json"))
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    figure_dir = Path(args.figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    raw = load_cifar10(args.data_dir)

    # Fixed test samples: first airplane and first automobile.
    sample_indices = {
        CLASS_NAMES[c]: int(np.flatnonzero(raw["y_test"] == c)[0]) for c in (0, 1)
    }

    entries: dict[int, dict[str, Any]] = {}
    stats: dict[str, Any] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for k in (1, 3, 5, 7):
        checkpoint_path = checkpoint_dir / f"kernel_k{k}.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        model = build_model(config)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        std = np.asarray(checkpoint["std"], dtype=np.float32)
        first_conv = model.features[0]
        weights = first_conv.weight.detach().cpu().numpy()

        # Activation statistics on 512 test images.
        x_batch = prepare_images(raw["x_test"][:512], mean, std).to(device)
        with torch.no_grad():
            maps = get_first_relu_maps(model, x_batch)
        sparsity = float((maps <= 0).mean())
        activation_mean = float(maps.mean())
        activation_std = float(maps.std())

        # Feature maps for the two fixed samples.
        sample_maps: dict[str, np.ndarray] = {}
        for class_name, index in sample_indices.items():
            x = prepare_images(raw["x_test"][index : index + 1], mean, std).to(device)
            sample_maps[class_name] = get_first_relu_maps(model, x)[0]

        result_path = ROOT / "results" / "studies" / "kernel_size" / f"k{k}.json"
        if result_path.exists():
            with result_path.open("r", encoding="utf-8") as f:
                result = json.load(f)
            val_accuracy = float(result["best_val_accuracy"])
        else:
            val_accuracy = None

        entries[k] = {
            "model": model,
            "weights": weights,
            "maps": sample_maps,
            "params": int(checkpoint.get("num_parameters", 0)),
            "val_accuracy": val_accuracy,
        }
        stats[f"k{k}"] = {
            "kernel_size": k,
            "num_parameters": int(checkpoint.get("num_parameters", 0)),
            "theoretical_receptive_field": receptive_field(k),
            "activation_mean": activation_mean,
            "activation_std": activation_std,
            "activation_sparsity": sparsity,
            "val_accuracy": val_accuracy,
        }
        print(
            f"[k={k}] params={stats[f'k{k}']['num_parameters']} "
            f"RF={stats[f'k{k}']['theoretical_receptive_field']} "
            f"sparsity={sparsity:.3f} val_acc={val_accuracy}"
        )

    # 1) Kernel filters figure (4 panels).
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.2))
    for ax, k in zip(axes.ravel(), (1, 3, 5, 7)):
        tile = make_filter_tile(entries[k]["weights"], n_filters=16, grid=4)
        ax.imshow(tile, interpolation="nearest")
        ax.set_title(
            f"k={k}  |  first 16 RGB filters  |  "
            f"{entries[k]['params'] / 1000:.0f}k params",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "First-layer convolution kernels (each filter min-max normalized)", fontsize=11
    )
    fig.tight_layout()
    fig.savefig(figure_dir / "kernel_filters.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # 2) Feature maps for each sample.
    for class_name, index in sample_indices.items():
        n_maps = 8
        fig, axes = plt.subplots(4, 1 + n_maps, figsize=(13.2, 6.6), squeeze=False)
        for row, k in enumerate((1, 3, 5, 7)):
            maps = entries[k]["maps"][class_name]  # (C, H, W)
            scores = maps.reshape(maps.shape[0], -1).std(axis=1)
            top_channels = np.argsort(-scores)[:n_maps]
            ax0 = axes[row, 0]
            ax0.imshow(raw["x_test"][index].transpose(1, 2, 0))
            ax0.set_ylabel(
                f"k={k}\n{entries[k]['params'] / 1000:.0f}k",
                fontsize=9,
            )
            ax0.set_xticks([])
            ax0.set_yticks([])
            if row == 0:
                ax0.set_title("Input", fontsize=9)
            for col, channel in enumerate(top_channels, start=1):
                ax = axes[row, col]
                feature_map = maps[channel]
                low, high = np.percentile(feature_map, [1, 99])
                if high <= low:
                    low, high = float(feature_map.min()), float(feature_map.max() + 1e-6)
                ax.imshow(feature_map, cmap="viridis", vmin=low, vmax=high)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"map {col}", fontsize=9)
        fig.suptitle(
            f"First-layer ReLU feature maps for a test {class_name} "
            f"(top-8 channels by spatial std)",
            fontsize=11,
        )
        fig.tight_layout()
        fig.savefig(
            figure_dir / f"kernel_feature_maps_{class_name}.png",
            dpi=170,
            bbox_inches="tight",
        )
        plt.close(fig)

    save_json(args.stats_output, {"samples": sample_indices, "stats": stats})
    print(f"[saved] figures under {figure_dir} and stats {args.stats_output}")


if __name__ == "__main__":
    main()
