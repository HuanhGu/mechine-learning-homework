"""Reconstruction metrics: PSNR and SSIM."""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
