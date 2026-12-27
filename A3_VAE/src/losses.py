"""VAE objective: Bernoulli reconstruction term + analytic KL divergence."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def kl_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Per-dimension KL(q(z_i|x) || N(0, 1)) in nats, shape [B, D]."""
    return -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q(z|x) || N(0, I)) in nats, summed over latent dimensions."""
    return kl_per_dim(mu, logvar).sum(dim=1)


def bernoulli_reconstruction(
    logits: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """Negative log-likelihood of Bernoulli pixels, summed over C*H*W per image."""
    nll = F.binary_cross_entropy_with_logits(logits, x, reduction="none")
    return nll.flatten(1).sum(dim=1)


def vae_loss(
    logits: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    free_bits: float = 0.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return total loss and detached components.

    L = E_q[ -log p(x|z) ] + beta * KL(q(z|x) || p(z))
    Both terms are summed over pixels/latent dims and averaged over the batch.

    With ``free_bits > 0`` each latent dimension is allowed to use up to
    ``free_bits`` nats without penalty (Kingma et al., 2016), which prevents
    posterior collapse (especially in conditional VAEs). The logged ``kl`` is
    always the un-clamped value so reports stay comparable.
    """
    recon = bernoulli_reconstruction(logits, x).mean()
    kl_dim = kl_per_dim(mu, logvar)
    kl = kl_dim.sum(dim=1).mean()
    if free_bits > 0.0:
        kl_penalty = kl_dim.clamp_min(free_bits).sum(dim=1).mean()
    else:
        kl_penalty = kl
    loss = recon + beta * kl_penalty
    num_pixels = x[0].numel()
    parts = {
        "recon": recon.detach(),
        "kl": kl.detach(),
        "kl_penalty": kl_penalty.detach(),
        "recon_pixel": (recon / num_pixels).detach(),
    }
    return loss, parts
