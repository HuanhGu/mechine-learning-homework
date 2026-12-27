"""Matplotlib helpers for image grids and report figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def to_numpy_images(images: torch.Tensor) -> np.ndarray:
    """[N, 3, H, W] in [0, 1] -> [N, H, W, 3] uint/clipped float."""
    images = images.detach().cpu().clamp(0, 1)
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    return images.permute(0, 2, 3, 1).numpy()


def plot_image_grid(
    images: torch.Tensor | np.ndarray,
    rows: int,
    cols: int,
    save_path: str,
    title: str | None = None,
    row_labels: list[str] | None = None,
    col_labels: list[str] | None = None,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 9,
    dpi: int = 150,
):
    arr = images if isinstance(images, np.ndarray) else to_numpy_images(images)
    if figsize is None:
        figsize = (cols * 1.1 + (0.8 if row_labels else 0.2), rows * 1.1 + 0.5)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=figsize,
        squeeze=False,
        gridspec_kw={"wspace": 0.04, "hspace": 0.04},
    )
    for i in range(rows):
        for j in range(cols):
            ax = axes[i, j]
            k = i * cols + j
            if k < len(arr):
                ax.imshow(arr[k], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    if row_labels is not None:
        for i, label in enumerate(row_labels):
            axes[i, 0].set_ylabel(
                label, rotation=0, ha="right", va="center", fontsize=fontsize
            )
    if col_labels is not None:
        for j, label in enumerate(col_labels):
            axes[0, j].set_title(label, fontsize=fontsize, pad=3)
    if title:
        fig.suptitle(title, fontsize=11, y=0.995)
    plt.subplots_adjust(left=0.02 if not row_labels else 0.2, bottom=0.02, top=0.95 if title else 0.99, right=0.99)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
