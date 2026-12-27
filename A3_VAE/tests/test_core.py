"""Unit tests for the VAE implementation, losses, metrics and data split."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import stratified_split_indices
from src.losses import bernoulli_reconstruction, kl_divergence, vae_loss
from src.metrics import (
    feature_diversity,
    frechet_distance,
    inception_score,
    mean_cov,
    psnr_per_image,
    ssim,
)
from src.models import VAE, build_model, count_parameters, grad_reverse


def tiny_model(**kwargs):
    cfg = dict(
        model="vae",
        latent_dim=8,
        channels=[8, 16, 32, 64],
        hidden_dim=32,
        beta=1.0,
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
    loss, parts = vae_loss(logits, x, mu, logvar, beta=2.0)
    assert torch.isfinite(loss)
    expected = parts["recon"] + 2.0 * parts["kl"]
    assert torch.allclose(loss.detach(), expected)
    assert torch.allclose(
        parts["recon_pixel"], parts["recon"] / (3 * 32 * 32), atol=1e-5
    )
    loss.backward()
    for tensor in (logits, mu, logvar):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    nll = bernoulli_reconstruction(logits.detach(), x)
    assert nll.shape == (4,)
    assert (nll > 0).all()


def test_reparameterization_shape_and_gradient():
    mu = torch.zeros(3, 4, requires_grad=True)
    logvar = torch.zeros(3, 4, requires_grad=True)
    z = VAE.reparameterize(mu, logvar)
    assert z.shape == (3, 4)
    z.sum().backward()
    assert mu.grad is not None and logvar.grad is not None
    # With zero mean/unit std, E[z] ~ 0 and Var ~ 1.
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
    assert (logvar > -50).all()
    recon = model.reconstruct(x)
    assert recon.shape == x.shape and recon.min() >= 0 and recon.max() <= 1
    samples, labels = model.sample(5, device=torch.device("cpu"))
    assert samples.shape == (5, 3, 32, 32)
    assert samples.min() >= 0 and samples.max() <= 1
    assert labels is None
    assert count_parameters(model) > 0


def test_cvae_shapes_and_condition_dependence():
    torch.manual_seed(0)
    model = tiny_model(model="cvae")
    x = torch.rand(3, 3, 32, 32)
    y = torch.tensor([0, 1, 9])
    logits, mu, logvar, z = model(x, y)
    assert logits.shape == x.shape
    assert mu.shape == (3, 8)

    # Same latent code, different labels must produce different outputs.
    z_fixed = torch.zeros(4, 8)
    labels = torch.tensor([0, 1, 2, 3])
    out = torch.sigmoid(model.decode(z_fixed, labels))
    assert not torch.allclose(out[0], out[1])
    assert out.shape == (4, 3, 32, 32)

    samples, sampled_y = model.sample(10, device=torch.device("cpu"))
    assert samples.shape == (10, 3, 32, 32)
    assert sampled_y.shape == (10,)
    assert sampled_y.min() >= 0 and sampled_y.max() < 10

    # Explicit labels are respected.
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
    assert ssim(x, x, window_size=5).item() > 0.99
    assert ssim(x, torch.rand_like(x)).item() < 0.7
    mean, per = psnr_per_image(x, x)
    assert per.shape == (2,)
    assert mean.item() > 90
    noisy = (x + 0.1 * torch.randn_like(x)).clamp(0, 1)
    assert psnr_per_image(x, noisy)[0].item() < 30


def test_frechet_distance_identical_and_different():
    torch.manual_seed(0)
    a = torch.randn(200, 6)
    b = torch.randn(200, 6) * 1.5 + 1.0
    mu_a, cov_a = mean_cov(a)
    mu_b, cov_b = mean_cov(b)
    fid_same = frechet_distance(mu_a, cov_a, mu_a, cov_a)
    fid_diff = frechet_distance(mu_a, cov_a, mu_b, cov_b)
    assert abs(fid_same) < 1e-4
    assert fid_diff > 0.1


def test_inception_score_and_diversity():
    torch.manual_seed(0)
    logits = torch.randn(100, 10)
    mean, std = inception_score(logits, splits=5)
    assert np.isfinite(mean) and mean > 1.0 and std >= 0
    feats = torch.randn(50, 16)
    div_random = feature_diversity(feats, n_pairs=200)
    div_same = feature_diversity(feats[:1].repeat(50, 1), n_pairs=200)
    assert div_random > 0.5
    assert abs(div_same) < 1e-6


def test_free_bits_penalty_and_grad_reverse():
    torch.manual_seed(0)
    logits = torch.zeros(2, 3, 32, 32)
    x = torch.rand(2, 3, 32, 32)
    mu = torch.zeros(2, 4)
    logvar = torch.zeros(2, 4)
    loss, parts = vae_loss(logits, x, mu, logvar, beta=1.0, free_bits=0.25)
    # Zero KL per dim -> clamped to 0.25 nats * 4 dims.
    assert torch.allclose(parts["kl_penalty"], torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(loss, parts["recon"] + 1.0, atol=1e-6)
    # Raw KL stays 0 for reporting.
    assert torch.allclose(parts["kl"], torch.tensor(0.0), atol=1e-6)

    z = torch.tensor([2.0], requires_grad=True)
    out = grad_reverse(z, 1.5)
    out.sum().backward()
    assert torch.allclose(z.grad, torch.tensor([-1.5]))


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
