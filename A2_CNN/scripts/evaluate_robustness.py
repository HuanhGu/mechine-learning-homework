#!/usr/bin/env python3
"""Evaluate robustness of checkpoints under common image corruptions.

Corruptions are applied to the official test images in [0, 1] pixel space:
Gaussian noise, Gaussian blur, brightness, contrast, translation and occlusion.
The test set is only used for final analysis; no model selection is performed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_cifar10  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import save_json  # noqa: E402


def gaussian_noise(x: torch.Tensor, sigma: float) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(x.shape, generator=generator)
    return (x + sigma * noise).clamp(0.0, 1.0)


def gaussian_blur(x: torch.Tensor) -> torch.Tensor:
    return TF.gaussian_blur(x, kernel_size=[3, 3], sigma=[1.0, 1.0])


def brightness(x: torch.Tensor) -> torch.Tensor:
    return (x * 0.6).clamp(0.0, 1.0)


def contrast(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * 0.5 + mean).clamp(0.0, 1.0)


def translation(x: torch.Tensor, pixels: int = 4) -> torch.Tensor:
    shifted = torch.zeros_like(x)
    shifted[:, :, pixels:, pixels:] = x[:, :, : 32 - pixels, : 32 - pixels]
    return shifted


def occlusion(x: torch.Tensor, size: int = 12) -> torch.Tensor:
    result = x.clone()
    start = (32 - size) // 2
    result[:, :, start : start + size, start : start + size] = 0.0
    return result


CORRUPTIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "clean": lambda x: x,
    "noise_0.10": lambda x: gaussian_noise(x, 0.10),
    "noise_0.20": lambda x: gaussian_noise(x, 0.20),
    "blur": gaussian_blur,
    "brightness_0.6": brightness,
    "contrast_0.5": contrast,
    "shift_4px": translation,
    "occlusion_12px": occlusion,
}


@torch.no_grad()
def accuracy_on(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> float:
    model.eval()
    correct = 0
    total = len(images)
    for start in range(0, total, batch_size):
        batch = images[start : start + batch_size].to(device)
        batch = (batch - mean) / std
        target = labels[start : start + batch_size].to(device)
        predictions = model(batch).argmax(dim=1)
        correct += int((predictions == target).sum().item())
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", default=None)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--output", default=str(ROOT / "results/final/robustness.json"))
    parser.add_argument("--figure", default=str(ROOT / "results/figures/robustness.png"))
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.names is not None and len(args.names) != len(args.checkpoints):
        raise SystemExit("--names and --checkpoints must have the same length")
    names = args.names or [Path(path).stem for path in args.checkpoints]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_cifar10(args.data_dir)
    x01 = torch.from_numpy(raw["x_test"]).float().div_(255.0)
    labels = torch.from_numpy(raw["y_test"]).long()

    models = []
    for path in args.checkpoints:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = build_model(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        mean = torch.as_tensor(checkpoint["mean"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.as_tensor(checkpoint["std"], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        models.append((model, mean, std))

    results: dict[str, dict[str, float]] = {name: {} for name in names}
    for corruption_name, corruption_fn in CORRUPTIONS.items():
        corrupted = corruption_fn(x01)
        for name, (model, mean, std) in zip(names, models):
            accuracy = accuracy_on(
                model, corrupted, labels, mean, std, device, args.batch_size
            )
            results[name][corruption_name] = accuracy
        print(
            f"[{corruption_name}] "
            + " ".join(f"{name}={results[name][corruption_name]:.4f}" for name in names),
            flush=True,
        )

    corruption_keys = [key for key in CORRUPTIONS if key != "clean"]
    mean_corrupted = {
        name: float(np.mean([results[name][key] for key in corruption_keys]))
        for name in names
    }
    summary = {
        "checkpoints": [str(path) for path in args.checkpoints],
        "names": names,
        "corruptions": list(CORRUPTIONS.keys()),
        "accuracy": results,
        "mean_corrupted_accuracy": mean_corrupted,
    }
    save_json(args.output, summary)
    print("[mean corrupted accuracy]", {k: round(v, 4) for k, v in mean_corrupted.items()})

    # Grouped bar chart.
    keys = list(CORRUPTIONS.keys())
    x = np.arange(len(keys))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    for idx, name in enumerate(names):
        values = [results[name][key] * 100.0 for key in keys]
        ax.bar(
            x + (idx - (len(names) - 1) / 2) * width,
            values,
            width=width,
            label=name,
        )
    ax.set_xticks(x, keys, rotation=25, ha="right")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Robustness to common corruptions (CIFAR-10 test set)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {args.output} and {args.figure}")


if __name__ == "__main__":
    main()
