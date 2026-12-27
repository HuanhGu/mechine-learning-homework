"""Helpers shared by evaluation and figure-generation scripts."""

from __future__ import annotations

import torch

from .models import build_model
from .utils import load_checkpoint


def load_checkpoint_model(path: str, device: torch.device | str = "cpu"):
    ckpt = load_checkpoint(path, map_location="cpu")
    model = build_model(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def generate_samples(
    model,
    n: int,
    device: torch.device | str = "cpu",
    batch_size: int = 500,
    labels: torch.Tensor | None = None,
    seed: int = 0,
):
    """Generate n images (mean of Bernoulli decoder). Returns (images, labels)."""
    device = torch.device(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    if model.conditional and labels is None:
        per_class = n // model.num_classes
        labels = torch.arange(model.num_classes).repeat_interleave(per_class)
        if labels.numel() < n:
            extra = torch.randint(0, model.num_classes, (n - labels.numel(),))
            labels = torch.cat([labels, extra])
    elif labels is not None:
        labels = labels.cpu()

    outputs = []
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        y = labels[start:end] if labels is not None else None
        probs, _ = model.sample(end - start, y=y, device=device)
        outputs.append(probs.cpu())
    return torch.cat(outputs, dim=0), labels
