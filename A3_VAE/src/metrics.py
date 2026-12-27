"""Evaluation metrics: SSIM, FID/IS with ImageNet Inception-v3, diversity."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torchvision.models as tv_models
from torchvision.models import Inception_V3_Weights

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def psnr_per_image(x: torch.Tensor, x_hat: torch.Tensor, eps: float = 1e-10):
    """Mean PSNR over a batch of images in [0, 1]. Returns (mean, per_image)."""
    mse = (x - x_hat).pow(2).flatten(1).mean(dim=1).clamp_min(eps)
    per_image = -10.0 * torch.log10(mse)
    return per_image.mean(), per_image


def _gaussian_window(window_size: int, sigma: float, channels: int, device, dtype):
    coords = torch.arange(window_size, device=device, dtype=dtype)
    coords = coords - window_size // 2
    g = torch.exp(-(coords.pow(2)) / (2 * sigma * sigma))
    g = g / g.sum()
    window = (g[:, None] @ g[None, :]).unsqueeze(0).unsqueeze(0)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def ssim(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Structural similarity index for [B, C, H, W] images in [0, 1]."""
    if x.size(-1) < window_size:
        window_size = x.size(-1) if x.size(-1) % 2 == 1 else x.size(-1) - 1
    channels = x.size(1)
    window = _gaussian_window(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(x, window, padding=pad, groups=channels)
    mu2 = F.conv2d(y, window, padding=pad, groups=channels)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2

    sigma1_sq = F.conv2d(x * x, window, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(y * y, window, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(x * y, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12
    )
    return ssim_map.mean()


class InceptionEvaluator:
    """FID / Inception Score / feature diversity using torchvision Inception-v3.

    Images are expected in [0, 1] with shape [N, 3, 32, 32] and are resized
    bilinearly to 299x299 and normalized with ImageNet statistics.
    """

    def __init__(self, device: torch.device | str = "cuda", batch_size: int = 128):
        self.device = torch.device(device)
        self.batch_size = batch_size
        weights = Inception_V3_Weights.IMAGENET1K_V1
        self.model = tv_models.inception_v3(
            weights=weights, transform_input=False, aux_logits=True
        ).to(self.device).eval()
        self._features = None
        self.model.avgpool.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._features = output.flatten(1)

    def _preprocess(self, images: torch.Tensor) -> torch.Tensor:
        x = images.to(self.device)
        if x.shape[-1] != 299:
            x = F.interpolate(
                x, size=(299, 299), mode="bilinear", align_corners=False
            )
        mean = IMAGENET_MEAN.to(x.device)
        std = IMAGENET_STD.to(x.device)
        return (x - mean) / std

    @torch.no_grad()
    def extract(self, images: torch.Tensor, return_logits: bool = False):
        """Return pooled features [N, 2048] and optionally logits [N, 1000]."""
        feats, logits = [], []
        n = images.shape[0]
        for start in range(0, n, self.batch_size):
            batch = self._preprocess(images[start : start + self.batch_size])
            out = self.model(batch)
            feats.append(self._features.float().cpu())
            if return_logits:
                logits.append(out.float().cpu())
        features = torch.cat(feats, dim=0)
        if return_logits:
            return features, torch.cat(logits, dim=0)
        return features


def mean_cov(features: torch.Tensor, device: torch.device | str = "cpu"):
    """Mean and unbiased covariance in float64."""
    x = features.to(device=device, dtype=torch.float64)
    mu = x.mean(dim=0)
    centered = x - mu
    cov = centered.T @ centered / max(1, x.shape[0] - 1)
    return mu, cov


def frechet_distance(
    mu1: torch.Tensor,
    cov1: torch.Tensor,
    mu2: torch.Tensor,
    cov2: torch.Tensor,
    eps: float = 1e-6,
) -> float:
    """Fréchet distance between two Gaussians (torch implementation)."""
    device = cov1.device
    mu1 = mu1.to(device=device, dtype=torch.float64)
    mu2 = mu2.to(device=device, dtype=torch.float64)
    cov1 = cov1.to(device=device, dtype=torch.float64)
    cov2 = cov2.to(device=device, dtype=torch.float64)
    diff = mu1 - mu2
    eye = torch.eye(cov1.shape[0], device=device, dtype=torch.float64)

    # Symmetric square root of PSD covariance matrix.
    vals1, vecs1 = torch.linalg.eigh((cov1 + cov1.T) / 2 + eps * eye)
    vals1 = vals1.clamp_min(0)
    sqrt_cov1 = (vecs1 * vals1.sqrt()) @ vecs1.T
    inner = sqrt_cov1 @ (cov2 + eps * eye) @ sqrt_cov1
    vals, _ = torch.linalg.eigh((inner + inner.T) / 2)
    trace_covmean = vals.clamp_min(0).sqrt().sum()
    fid = (
        diff.dot(diff)
        + torch.trace(cov1)
        + torch.trace(cov2)
        - 2.0 * trace_covmean
    )
    return max(0.0, float(fid.item()))


def inception_score(
    logits: torch.Tensor, splits: int = 10
) -> tuple[float, float]:
    """Inception Score computed from ImageNet Inception logits."""
    probs = F.softmax(logits.to(torch.float64), dim=1)
    n = probs.shape[0]
    split_size = n // splits
    if split_size == 0:
        splits, split_size = 1, n
    scores = []
    for k in range(splits):
        part = probs[k * split_size : (k + 1) * split_size]
        py = part.mean(dim=0, keepdim=True)
        kl = (
            part * (torch.log(part + 1e-10) - torch.log(py + 1e-10))
        ).sum(dim=1).mean()
        scores.append(torch.exp(kl))
    scores = torch.stack(scores)
    return float(scores.mean().item()), float(scores.std().item())


def feature_diversity(
    features: torch.Tensor, n_pairs: int = 4000, seed: int = 0
) -> float:
    """Mean pairwise cosine distance between random generated samples."""
    x = F.normalize(features.to(torch.float64), dim=1)
    n = x.shape[0]
    gen = torch.Generator().manual_seed(seed)
    i = torch.randint(0, n, (n_pairs,), generator=gen)
    j = torch.randint(0, n, (n_pairs,), generator=gen)
    mask = i != j
    i, j = i[mask], j[mask]
    cos = (x[i] * x[j]).sum(dim=1)
    return float((1.0 - cos).mean().item())
