"""Simple fully-connected VAE and conditional VAE for CIFAR-10."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    """Fully-connected VAE with optional one-hot class conditioning.

    Encoder: 3072 (+10 for class) -> 512 -> 256 -> (mu, logvar)
    Decoder: latent (+10 for class) -> 256 -> 512 -> 3072 logits
    """

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 512,
        hidden_dim2: int = 256,
        conditional: bool = False,
        num_classes: int = 10,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.conditional = conditional
        self.num_classes = num_classes

        enc_in = 3 * 32 * 32 + (num_classes if conditional else 0)
        self.flatten = nn.Flatten()
        self.encoder = nn.Sequential(
            nn.Linear(enc_in, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim2),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(hidden_dim2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim2, latent_dim)

        dec_in = latent_dim + (num_classes if conditional else 0)
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, hidden_dim2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3 * 32 * 32),
        )
        self.label_head = (
            nn.Linear(latent_dim, num_classes) if conditional else None
        )

    def _onehot(self, y: torch.Tensor) -> torch.Tensor:
        return F.one_hot(y.long(), self.num_classes).float()

    def encode(self, x: torch.Tensor, y: torch.Tensor | None = None):
        h = self.flatten(x)
        if self.conditional:
            if y is None:
                raise ValueError("conditional VAE requires labels for encoding")
            h = torch.cat([h, self._onehot(y)], dim=1)
        h = self.encoder(h)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        if self.conditional:
            if y is None:
                raise ValueError("conditional VAE requires labels for decoding")
            z = torch.cat([z, self._onehot(y)], dim=1)
        return self.decoder(z).view(-1, 3, 32, 32)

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

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, y: torch.Tensor | None = None):
        mu, _ = self.encode(x, y)
        return torch.sigmoid(self.decode(mu, y))

    @torch.no_grad()
    def sample(
        self,
        n: int,
        y: torch.Tensor | None = None,
        device: torch.device | None = None,
    ):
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
    model_type = config.get("model", "vae")
    if model_type not in ("vae", "cvae"):
        raise ValueError(f"unknown model type: {model_type}")
    return VAE(
        latent_dim=config.get("latent_dim", 64),
        hidden_dim=config.get("hidden_dim", 512),
        hidden_dim2=config.get("hidden_dim2", 256),
        conditional=model_type == "cvae",
        num_classes=config.get("num_classes", 10),
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
