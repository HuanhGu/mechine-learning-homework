#!/usr/bin/env python3
"""Draw the system diagram for Bonus 2 (design only, no implementation)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures" / "fig_bonus2_framework.png"

fig, ax = plt.subplots(figsize=(13, 5.8))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

boxes = [
    (
        0.015,
        0.34,
        0.13,
        0.36,
        "#e8f0fe",
        "Input\n\nNatural image I\nTask type\nUser profile u:\ndevice resolution,\ntactile preference,\ndifficulty level",
    ),
    (
        0.185,
        0.34,
        0.16,
        0.36,
        "#e6f4ea",
        "1. Multimodal\nsemantic parsing\n\nSAM segmentation\nDepth / saliency\nCLIP caption\n→ layout map,\nimportance + depth\nlayers",
    ),
    (
        0.385,
        0.34,
        0.17,
        0.36,
        "#fff1e0",
        "2. Conditional\ntactile diffusion\n\nControlNet-LDM\nedge + layout + text\nconditions\n→ candidate\nmulti-level\nheight maps H",
    ),
    (
        0.595,
        0.34,
        0.17,
        0.36,
        "#fce8e6",
        "3. Tactile readability\nconstraint module\n\ndifferentiable\nwidth / spacing /\ndensity / connectivity\nscorer + guidance\n→ repair, simplify,\nvectorize",
    ),
    (
        0.805,
        0.34,
        0.18,
        0.36,
        "#f3e8fd",
        "4. Personalization\n& feedback loop\n\ncandidate variants\nuser selections /\ncorrections\nLoRA / DPO update\nuncertainty flags",
    ),
]

for x, y, w, h, color, text in boxes:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        linewidth=1.2,
        edgecolor="#444444",
        facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=8.2,
        linespacing=1.15,
    )

for x0, x1 in [(0.153, 0.177), (0.353, 0.377), (0.563, 0.587), (0.773, 0.797)]:
    ax.add_patch(
        FancyArrowPatch(
            (x0, 0.52),
            (x1, 0.52),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.5,
            color="#333333",
        )
    )

# Feedback arrow from stage 4 back to stage 2.
ax.add_patch(
    FancyArrowPatch(
        (0.895, 0.335),
        (0.47, 0.335),
        connectionstyle="arc3,rad=-0.22",
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.4,
        linestyle="--",
        color="#7b1fa2",
    )
)
ax.text(
    0.68,
    0.125,
    "user preference / difficulty adaptation",
    color="#7b1fa2",
    fontsize=8.5,
    ha="center",
)

# Output + evaluation band.
output_box = FancyBboxPatch(
    (0.595, 0.745),
    0.39,
    0.09,
    boxstyle="round,pad=0.008,rounding_size=0.015",
    linewidth=1.0,
    edgecolor="#666666",
    facecolor="#fafafa",
)
ax.add_patch(output_box)
ax.text(
    0.79,
    0.79,
    "Output: height map (0 / 0.4 / 0.8 / 1.0 mm), SVG outline, embosser PDF / 3D relief",
    ha="center",
    va="center",
    fontsize=7.8,
)
ax.add_patch(
    FancyArrowPatch(
        (0.80, 0.70),
        (0.80, 0.745),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.2,
        color="#555555",
    )
)

eval_box = FancyBboxPatch(
    (0.10, 0.02),
    0.80,
    0.07,
    boxstyle="round,pad=0.008,rounding_size=0.015",
    linewidth=1.0,
    edgecolor="#666666",
    facecolor="#fffde7",
)
ax.add_patch(eval_box)
ax.text(
    0.50,
    0.055,
    "Evaluation: constraint violation rate • semantic / layout fidelity • blind-user identification & comprehension • NASA-TLX • physical emboss / 3D-print validation",
    ha="center",
    va="center",
    fontsize=8.1,
)

ax.text(
    0.5,
    0.955,
    "ViTac-Gen: image-grounded, readability-constrained, personalized tactile graphics generation",
    ha="center",
    va="center",
    fontsize=11.5,
    fontweight="bold",
)
ax.text(
    0.5,
    0.90,
    "(design proposal for Bonus 2; no implementation required)",
    ha="center",
    va="center",
    fontsize=8.5,
    color="#555555",
)

OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=170, bbox_inches="tight")
plt.close(fig)
print(f"saved {OUT}")
