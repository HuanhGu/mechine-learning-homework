"""Unit tests for the simple VAE/CVAE implementation, losses, metrics and data split."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import stratified_split_indices
from src.losses import bernoulli_reconstruction, kl_divergence, vae_loss
from src.metrics import psnr_per_image, ssim
from src.models import VAE, build_model, count_parameters, grad_reverse


def tiny_model(**kwargs):
    cfg = dict(
        model="vae",
        latent_dim=8,
        hidden_dim=32,
        hidden_dim2=16,
    )
    cfg.update(kwargs)
    return build_model(cfg)


def test_kl_zero_for_standard_normal():
    mu = torch.zeros(4, 8)
    logvar = torch.zeros(4, 8)
    assert torch.allclose(kl_divergence(mu, logvar), torch.zeros(4), atol=1e-6)


def test_kl_matches_monte_carlo_estimate():
    torch.manual_seed(0)
    mu = torch.randn(3, 5) * 0.5
    logvar = torch.randn(3, 5) * 0.2
    analytic = kl_divergence(mu, logvar)
    std = torch.exp(0.5 * logvar)
    eps = torch.randn(20000, 3, 5)
    z = mu.unsqueeze(0) + eps * std.unsqueeze(0)
    log_q = -0.5 * (((z - mu) / std) ** 2 + logvar + np.log(2 * np.pi)).sum(-1)
    log_p = -0.5 * (z**2 + np.log(2 * np.pi)).sum(-1)
    mc = (log_q - log_p).mean(dim=0)
    assert torch.allclose(analytic, mc, atol=0.1)


def test_vae_loss_components_and_gradients():
    torch.manual_seed(1)
    logits = torch.randn(4, 3, 32, 32, requires_grad=True)
    x = torch.rand(4, 3, 32, 32)
    mu = torch.randn(4, 8, requires_grad=True)
    logvar = (torch.randn(4, 8) * 0.1).requires_grad_(True)
    loss, parts = vae_loss(logits, x, mu, logvar)
    assert torch.isfinite(loss)
    assert torch.allclose(loss.detach(), parts["recon"] + parts["kl"])
    loss.backward()
    for tensor in (logits, mu, logvar):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    nll = bernoulli_reconstruction(logits.detach(), x)
    assert nll.shape == (4,) and (nll > 0).all()


def test_free_bits_penalty_and_grad_reverse():
    torch.manual_seed(0)
    logits = torch.zeros(2, 3, 32, 32)
    x = torch.rand(2, 3, 32, 32)
    mu = torch.zeros(2, 4)
    logvar = torch.zeros(2, 4)
    loss, parts = vae_loss(logits, x, mu, logvar, kl_weight=1.0, free_bits=0.25)
    assert torch.allclose(parts["kl"], torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(loss, parts["recon"] + 1.0, atol=1e-5)

    z = torch.tensor([2.0], requires_grad=True)
    out = grad_reverse(z, 1.5)
    out.sum().backward()
    assert torch.allclose(z.grad, torch.tensor([-1.5]))


def test_reparameterization_shape_and_gradient():
    mu = torch.zeros(3, 4, requires_grad=True)
    logvar = torch.zeros(3, 4, requires_grad=True)
    z = VAE.reparameterize(mu, logvar)
    assert z.shape == (3, 4)
    z.sum().backward()
    assert mu.grad is not None and logvar.grad is not None
    torch.manual_seed(0)
    samples = VAE.reparameterize(torch.zeros(20000, 1), torch.zeros(20000, 1))
    assert samples.mean().abs().item() < 0.03
    assert abs(samples.var().item() - 1.0) < 0.03


def test_vae_forward_and_sampling_shapes():
    torch.manual_seed(0)
    model = tiny_model()
    x = torch.rand(2, 3, 32, 32)
    logits, mu, logvar, z = model(x)
    assert logits.shape == x.shape
    assert mu.shape == logvar.shape == z.shape == (2, 8)
    recon = model.reconstruct(x)
    assert recon.shape == x.shape and recon.min() >= 0 and recon.max() <= 1
    samples, labels = model.sample(5, device=torch.device("cpu"))
    assert samples.shape == (5, 3, 32, 32)
    assert labels is None
    assert count_parameters(model) > 0


def test_cvae_shapes_and_condition_dependence():
    torch.manual_seed(0)
    model = tiny_model(model="cvae")
    x = torch.rand(3, 3, 32, 32)
    y = torch.tensor([0, 1, 9])
    logits, mu, logvar, z = model(x, y)
    assert logits.shape == x.shape and mu.shape == (3, 8)

    z_fixed = torch.zeros(4, 8)
    labels = torch.tensor([0, 1, 2, 3])
    out = torch.sigmoid(model.decode(z_fixed, labels))
    assert not torch.allclose(out[0], out[1])

    samples, sampled_y = model.sample(10, device=torch.device("cpu"))
    assert samples.shape == (10, 3, 32, 32)
    assert sampled_y.shape == (10,)
    fixed_y = torch.tensor([5, 5, 5])
    s2, y2 = model.sample(3, y=fixed_y, device=torch.device("cpu"))
    assert torch.equal(y2.cpu(), fixed_y)

    with pytest.raises(ValueError):
        model.encode(x)


def test_conditional_encoder_uses_label():
    torch.manual_seed(0)
    model = tiny_model(model="cvae").eval()
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        mu_a, _ = model.encode(x, torch.tensor([0, 0]))
        mu_b, _ = model.encode(x, torch.tensor([1, 1]))
    assert not torch.allclose(mu_a, mu_b)


def test_ssim_and_psnr():
    x = torch.rand(2, 3, 32, 32)
    assert torch.allclose(ssim(x, x), torch.ones(()), atol=1e-5)
    assert ssim(x, torch.rand_like(x)).item() < 0.7
    mean, per = psnr_per_image(x, x)
    assert per.shape == (2,) and mean.item() > 90
    noisy = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    assert psnr_per_image(x, noisy)[0].item() < 30


def test_stratified_split_balanced_and_disjoint():
    targets = np.repeat(np.arange(10), 100)
    train_idx, val_idx = stratified_split_indices(targets, val_size=100, seed=42)
    assert len(val_idx) == 100 and len(train_idx) == 900
    assert len(set(train_idx) & set(val_idx)) == 0
    val_labels = targets[val_idx]
    for c in range(10):
        assert (val_labels == c).sum() == 10
    assert len(set(train_idx)) + len(set(val_idx)) == len(targets)


def test_seed_reproducibility_of_split():
    targets = np.repeat(np.arange(10), 50)
    tr1, va1 = stratified_split_indices(targets, val_size=50, seed=7)
    tr2, va2 = stratified_split_indices(targets, val_size=50, seed=7)
    assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
