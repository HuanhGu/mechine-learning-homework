"""Convolutional VAE and class-conditional VAE for CIFAR-10."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import vae_loss


class ConvEncoder(nn.Module):
    """Four stride-2 convolutions: 32x32 -> 16 -> 8 -> 4 -> 2."""

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        channels: tuple[int, ...] = (64, 128, 256, 512),
        hidden_dim: int = 512,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_channels
        for c_out in channels:
            layers += [
                nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            ]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels[-1] * 2 * 2, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.fc(self.conv(x))
        return self.fc_mu(h), self.fc_logvar(h)


class ConvDecoder(nn.Module):
    """Latent code -> 4x4 feature map -> 8 -> 16 -> 32 -> 3 logits."""

    def __init__(
        self,
        latent_dim: int,
        channels: tuple[int, ...] = (64, 128, 256, 512),
        out_channels: int = 3,
    ):
        super().__init__()
        ch = list(channels)
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, ch[-1] * 4 * 4),
            nn.ReLU(inplace=True),
        )
        layers: list[nn.Module] = []
        for i in range(len(ch) - 1, 0, -1):
            layers += [
                nn.ConvTranspose2d(
                    ch[i], ch[i - 1], kernel_size=4, stride=2, padding=1, bias=False
                ),
                nn.BatchNorm2d(ch[i - 1]),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv2d(ch[0], out_channels, kernel_size=3, padding=1))
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.size(0), -1, 4, 4)
        return self.deconv(h)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 1.0):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, alpha)


class VAE(nn.Module):
    """Convolutional variational autoencoder with optional class conditioning.

    With ``conditional=True`` the encoder receives a learned class-condition
    map concatenated to the image, and the decoder concatenates the class
    embedding to the latent code (standard CVAE formulation).
    """

    def __init__(
        self,
        latent_dim: int = 128,
        beta: float = 1.0,
        channels: tuple[int, ...] = (64, 128, 256, 512),
        conditional: bool = False,
        num_classes: int = 10,
        embed_dim: int = 32,
        cond_channels: int = 16,
        hidden_dim: int = 512,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta
        self.conditional = conditional
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.cond_channels = cond_channels

        if conditional:
            self.class_embed = nn.Embedding(num_classes, embed_dim)
            self.cond_proj = nn.Linear(embed_dim, cond_channels)
            self.label_head = nn.Linear(latent_dim, num_classes)
            enc_in = 3 + cond_channels
            dec_in = latent_dim + embed_dim
        else:
            self.class_embed = None
            self.cond_proj = None
            self.label_head = None
            enc_in = 3
            dec_in = latent_dim

        self.encoder = ConvEncoder(
            in_channels=enc_in,
            latent_dim=latent_dim,
            channels=tuple(channels),
            hidden_dim=hidden_dim,
        )
        self.decoder = ConvDecoder(
            latent_dim=dec_in, channels=tuple(channels), out_channels=3
        )

    def _condition_map(self, y: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        emb = self.class_embed(y)
        cond = self.cond_proj(emb)
        return cond.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, size[0], size[1])

    def encode(self, x: torch.Tensor, y: torch.Tensor | None = None):
        if self.conditional:
            if y is None:
                raise ValueError("conditional VAE requires labels for encoding")
            cond_map = self._condition_map(y, x.shape[-2:])
            x = torch.cat([x, cond_map], dim=1)
        return self.encoder(x)

    def decode(self, z: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        if self.conditional:
            if y is None:
                raise ValueError("conditional VAE requires labels for decoding")
            emb = self.class_embed(y)
            z = torch.cat([z, emb], dim=1)
        return self.decoder(z)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor, y: torch.Tensor | None = None):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z, y)
        return logits, mu, logvar, z

    def loss(self, x: torch.Tensor, y: torch.Tensor | None = None):
        logits, mu, logvar, _ = self(x, y)
        return vae_loss(logits, x, mu, logvar, beta=self.beta)

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, y: torch.Tensor | None = None):
        """Deterministic reconstruction using the posterior mean."""
        mu, _ = self.encode(x, y)
        return torch.sigmoid(self.decode(mu, y))

    @torch.no_grad()
    def sample(
        self,
        n: int,
        y: torch.Tensor | None = None,
        device: torch.device | None = None,
    ):
        """Sample from the prior and decode. Returns (probabilities, labels)."""
        if device is None:
            device = next(self.parameters()).device
        if self.conditional:
            if y is None:
                y = torch.randint(0, self.num_classes, (n,), device=device)
            else:
                y = y.to(device)
        else:
            y = None
        z = torch.randn(n, self.latent_dim, device=device)
        logits = self.decode(z, y)
        return torch.sigmoid(logits), y


def build_model(config: dict) -> VAE:
    """Construct a VAE/CVAE from a config dictionary."""
    model_type = config.get("model", "vae")
    if model_type not in ("vae", "cvae"):
        raise ValueError(f"unknown model type: {model_type}")
    return VAE(
        latent_dim=config.get("latent_dim", 128),
        beta=config.get("beta", 1.0),
        channels=tuple(config.get("channels", (64, 128, 256, 512))),
        conditional=model_type == "cvae",
        num_classes=config.get("num_classes", 10),
        embed_dim=config.get("embed_dim", 32),
        cond_channels=config.get("cond_channels", 16),
        hidden_dim=config.get("hidden_dim", 512),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
