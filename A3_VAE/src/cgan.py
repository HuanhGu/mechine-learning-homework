"""Conditional DCGAN for CIFAR-10 (used as an additional comparison in Bonus 1)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class ConditionalGenerator(nn.Module):
    def __init__(
        self,
        latent_dim: int = 128,
        num_classes: int = 10,
        channels: tuple[int, ...] = (256, 128, 64, 32),
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.channels = tuple(channels)
        self.fc = nn.Linear(latent_dim + num_classes, channels[0] * 4 * 4)
        layers: list[nn.Module] = [
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        ]
        for i in range(len(channels) - 1):
            layers += [
                nn.ConvTranspose2d(
                    channels[i], channels[i + 1], 4, 2, 1, bias=False
                ),
                nn.BatchNorm2d(channels[i + 1]),
                nn.ReLU(inplace=True),
            ]
        layers += [
            nn.Conv2d(channels[-1], 3, kernel_size=3, padding=1),
            nn.Tanh(),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(y, self.num_classes).float()
        h = self.fc(torch.cat([z, onehot], dim=1))
        h = h.view(-1, self.channels[0], 4, 4)
        return self.net(h)


class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes
        self.conv = nn.Sequential(
            spectral_norm(nn.Conv2d(3 + num_classes, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(128, 256, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(256, 256, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = spectral_norm(nn.Linear(256 * 2 * 2, 1))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        onehot = F.one_hot(y, self.num_classes).float()
        cond = onehot[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
        h = self.conv(torch.cat([x, cond], dim=1))
        return self.fc(h.flatten(1))


class CGAN(nn.Module):
    """Wrapper exposing a VAE-like sampling API (samples in [0, 1])."""

    def __init__(
        self,
        latent_dim: int = 128,
        num_classes: int = 10,
        channels: tuple[int, ...] = (256, 128, 64, 32),
    ):
        super().__init__()
        self.conditional = True
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.generator = ConditionalGenerator(
            latent_dim=latent_dim, num_classes=num_classes, channels=channels
        )
        self.discriminator = ConditionalDiscriminator(num_classes=num_classes)

    @torch.no_grad()
    def sample(
        self,
        n: int,
        y: torch.Tensor | None = None,
        device: torch.device | None = None,
    ):
        if device is None:
            device = next(self.parameters()).device
        if y is None:
            y = torch.randint(0, self.num_classes, (n,), device=device)
        else:
            y = y.to(device)
        z = torch.randn(n, self.latent_dim, device=device)
        images = self.generator(z, y)
        return (images * 0.5 + 0.5).clamp(0, 1), y


def build_cgan(config: dict) -> CGAN:
    return CGAN(
        latent_dim=config.get("latent_dim", 128),
        num_classes=config.get("num_classes", 10),
        channels=tuple(config.get("g_channels", (256, 128, 64, 32))),
    )
