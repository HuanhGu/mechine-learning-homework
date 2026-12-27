#!/usr/bin/env python3
"""Generate all report figures and CSV tables from checkpoints/evaluation JSONs."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES, get_cifar10_datasets
from src.eval_utils import encode_loader, generate_samples, load_checkpoint_model
from src.plotting import plot_image_grid, to_numpy_images
from src.utils import ensure_dir, load_json

FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"
RUNS_DIR = ROOT / "results" / "runs"
EVAL_DIR = ROOT / "results" / "eval"
CKPT_DIR = ROOT / "checkpoints"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_eval(name: str):
    path = EVAL_DIR / f"{name}.json"
    return load_json(path) if path.exists() else None


def load_run(name: str):
    path = RUNS_DIR / f"{name}.json"
    return load_json(path) if path.exists() else None


def save_fig(fig, name: str):
    path = FIG_DIR / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] saved {path}", flush=True)


# ---------------------------------------------------------------------------
# Main VAE figures
# ---------------------------------------------------------------------------
def fig_loss_curves():
    run = load_run("vae_b1_z128")
    if run is None:
        return
    hist = run["history"]
    epochs = [h["epoch"] for h in hist]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    keys = [
        ("loss", "Total loss (ELBO)"),
        ("recon", "Reconstruction NLL (sum over pixels)"),
        ("kl", "KL(q(z|x) || N(0,I)) [nats]"),
        ("psnr", "Validation PSNR [dB] (sampled z)"),
    ]
    for ax, (key, title) in zip(axes.flat, keys):
        if key == "psnr":
            ax.plot(epochs, [h["val"][key] for h in hist], label="val", color="C0")
        else:
            ax.plot(
                epochs,
                [h["train"][key] for h in hist],
                label="train",
                color="C0",
                alpha=0.85,
            )
            ax.plot(
                epochs,
                [h["val"][key] for h in hist],
                label="val",
                color="C1",
                alpha=0.85,
            )
        ax.axvline(
            run["best_epoch"],
            color="gray",
            linestyle="--",
            linewidth=1,
            label=f"best epoch ({run['best_epoch']})",
        )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"VAE training curves (β=1, latent dim=128, {run['num_params']/1e6:.2f}M params)",
        fontsize=12,
    )
    fig.tight_layout()
    save_fig(fig, "fig_loss_curves.png")


def fig_samples_vae():
    model, _ = load_checkpoint_model(str(CKPT_DIR / "vae_b1_z128.pt"), device())
    images, _ = generate_samples(model, 100, device=device(), seed=123)
    plot_image_grid(
        images, 10, 10, str(FIG_DIR / "fig_samples_vae.png"),
        title="Unconditional VAE samples from prior z ~ N(0, I)", dpi=150,
    )
    print("[fig] saved fig_samples_vae.png", flush=True)


def _class_test_indices():
    _, _, test_set = get_cifar10_datasets(data_dir=str(ROOT / "data"))
    targets = np.asarray(test_set.targets)
    indices = [int(np.where(targets == c)[0][0]) for c in range(10)]
    images = torch.stack([test_set[i][0] for i in indices])
    labels = torch.tensor([test_set[i][1] for i in indices])
    return test_set, images, labels


def fig_reconstructions():
    model, _ = load_checkpoint_model(str(CKPT_DIR / "vae_b1_z128.pt"), device())
    _, real, labels = _class_test_indices()
    with torch.no_grad():
        recon = model.reconstruct(
            real.to(device()), labels.to(device()) if model.conditional else None
        ).cpu()
    grid = torch.cat([real, recon], dim=0)
    ev = load_eval("vae_b1_z128")
    title = "VAE reconstructions (posterior mean, one test image per class)"
    if ev:
        r = ev["test_reconstruction"]
        title += f"  —  PSNR {r['psnr']:.2f} dB, SSIM {r['ssim']:.3f}"
    plot_image_grid(
        grid, 2, 10, str(FIG_DIR / "fig_reconstructions.png"),
        title=title, row_labels=["Real", "Recon"], col_labels=CLASS_NAMES,
        fontsize=7,
    )
    print("[fig] saved fig_reconstructions.png", flush=True)


def fig_interpolation():
    model, _ = load_checkpoint_model(str(CKPT_DIR / "vae_b1_z128.pt"), device())
    test_set, _, _ = _class_test_indices()
    targets = np.asarray(test_set.targets)
    i0 = int(np.where(targets == 0)[0][5])  # airplane
    i1 = int(np.where(targets == 3)[0][5])  # cat
    x = torch.stack([test_set[i0][0], test_set[i1][0]])
    with torch.no_grad():
        mu, _ = model.encode(x.to(device()))
        steps = torch.linspace(0, 1, 8, device=device()).view(-1, 1)
        z = (1 - steps) * mu[0:1] + steps * mu[1:2]
        logits = model.decode(z)
        imgs = torch.sigmoid(logits).cpu()
    plot_image_grid(
        imgs, 1, 8, str(FIG_DIR / "fig_interpolation.png"),
        title="Latent interpolation between posterior means of airplane (left) and cat (right)",
    )
    print("[fig] saved fig_interpolation.png", flush=True)


def fig_latent_traversal():
    ev = load_eval("vae_b1_z128")
    model, _ = load_checkpoint_model(str(CKPT_DIR / "vae_b1_z128.pt"), device())
    var = np.array(ev["latent"]["var_per_dim"])
    dims = np.argsort(var)[::-1][:8]
    latent_dim = model.latent_dim
    values = torch.linspace(-2.0, 2.0, 7)
    test_set, _, _ = _class_test_indices()
    targets = np.asarray(test_set.targets)
    idx = int(np.where(targets == 1)[0][2])  # an automobile test image
    base_x = test_set[idx][0].unsqueeze(0).to(device())
    with torch.no_grad():
        base_mu, _ = model.encode(base_x)
        rows = []
        for d in dims:
            z = base_mu.repeat(7, 1)
            z[:, d] = values
            rows.append(torch.sigmoid(model.decode(z)).cpu())
    imgs = torch.cat(rows, dim=0)
    labels = [f"z[{int(d)}]" for d in dims]
    plot_image_grid(
        imgs, 8, 7, str(FIG_DIR / "fig_latent_traversal.png"),
        title="Latent traversal around a test automobile: one dim varied from -2 to +2",
        row_labels=labels, fontsize=8,
    )
    print("[fig] saved fig_latent_traversal.png", flush=True)


def fig_active_units():
    ev = load_eval("vae_b1_z128")
    if ev is None:
        return
    lat = ev["latent"]
    kl = np.array(lat["kl_per_dim"])
    var = np.array(lat["var_per_dim"])
    order = np.argsort(kl)[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].bar(np.arange(len(kl)), kl[order], color="C0")
    axes[0].set_title("Mean KL per latent dimension (sorted)")
    axes[0].set_xlabel("sorted dimension index")
    axes[0].set_ylabel("KL [nats]")
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(
        np.arange(len(var)), var[order], color="C1"
    )
    axes[1].axhline(lat["threshold"], color="black", linestyle="--", linewidth=1,
                    label=f"threshold={lat['threshold']}")
    axes[1].set_title(
        f"Var(E[z_i | x]) — {lat['active_units']}/{lat['latent_dim']} active units"
    )
    axes[1].set_xlabel("sorted dimension index")
    axes[1].set_ylabel("variance")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_active_units.png")


def fig_latent2_space():
    ckpt_path = CKPT_DIR / "latent_2.pt"
    if not ckpt_path.exists():
        return
    model, _ = load_checkpoint_model(str(ckpt_path), device())
    _, val_set, _ = get_cifar10_datasets(data_dir=str(ROOT / "data"))
    loader = DataLoader(val_set, batch_size=512, shuffle=False)
    enc = encode_loader(model, loader, device())
    mu = enc["mu"].numpy()[:2000]
    labels = enc["labels"].numpy()[:2000]
    fig = plt.figure(figsize=(10, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25])
    ax = fig.add_subplot(gs[0, 0])
    cmap = plt.get_cmap("tab10")
    for c in range(10):
        m = labels == c
        ax.scatter(mu[m, 0], mu[m, 1], s=6, alpha=0.6, color=cmap(c),
                   label=CLASS_NAMES[c])
    ax.set_title("Posterior means on validation set (latent dim=2)")
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2, loc="best", markerscale=1.5)

    n = 10
    vals = torch.linspace(-3, 3, n)
    cols, rows = torch.meshgrid(vals, vals, indexing="xy")
    z = torch.stack([cols.reshape(-1), rows.reshape(-1)], dim=1).to(device())
    with torch.no_grad():
        imgs = torch.sigmoid(model.decode(z)).cpu()
    mosaic = (
        to_numpy_images(imgs)
        .reshape(n, n, 32, 32, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(n * 32, n * 32, 3)
    )
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(mosaic, extent=[-3, 3, -3, 3], origin="lower")
    ax2.set_title("Decoder samples on a 2D grid (z1 horizontal, z2 vertical)")
    ax2.set_xlabel("z1")
    ax2.set_ylabel("z2")
    fig.tight_layout()
    save_fig(fig, "fig_latent2_space.png")


# ---------------------------------------------------------------------------
# Ablations
# ---------------------------------------------------------------------------
def _metric_row(name: str):
    ev = load_eval(name)
    run = load_run(name) or {}
    if ev is None:
        return None
    rec = ev.get("test_reconstruction", {})
    latent = ev.get("latent", {})
    cls = ev.get("classifier", {})
    cls_b = ev.get("classifier_blur", {})
    inc = ev.get("inception_score", {})
    row = {
        "name": name,
        "model": ev["config"].get("model", ""),
        "latent_dim": ev["config"].get("latent_dim", ""),
        "beta": ev["config"].get("beta", ""),
        "epochs": ev["config"].get("epochs", ""),
        "params": ev.get("num_params", ""),
        "best_epoch": run.get("best_epoch", ""),
        "best_val_loss": run.get("best_val_loss", ""),
        "test_elbo": rec.get("elbo", ""),
        "test_recon": rec.get("recon", ""),
        "test_kl": rec.get("kl", ""),
        "test_mse": rec.get("mse", ""),
        "test_psnr": rec.get("psnr", ""),
        "test_ssim": rec.get("ssim", ""),
        "active_units": latent.get("active_units", ""),
        "fid": ev.get("fid", ""),
        "is_mean": inc.get("mean", ""),
        "is_std": inc.get("std", ""),
        "diversity": cls.get("feature_diversity", ""),
        "confidence": cls.get("mean_confidence", ""),
        "marginal_entropy": cls.get("marginal_entropy", ""),
        "cond_acc": cls.get("conditional_accuracy", ""),
        "confidence_blur": cls_b.get("mean_confidence", ""),
        "marginal_entropy_blur": cls_b.get("marginal_entropy", ""),
        "cond_acc_blur": cls_b.get("conditional_accuracy", ""),
        "within_class_div": cls_b.get(
            "within_class_diversity", cls.get("within_class_diversity", "")
        ),
    }
    return row


def _write_csv(rows, path: Path):
    rows = [r for r in rows if r is not None]
    if not rows:
        return
    ensure_dir(path)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(v) for k, v in row.items()})
    print(f"[table] saved {path}", flush=True)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def fig_beta_ablation():
    betas = [0.1, 1.0, 4.0, 16.0]
    names = [f"beta_{b:g}" for b in betas]
    evals = [(b, load_eval(n)) for b, n in zip(betas, names)]
    evals = [(b, e) for b, e in evals if e is not None]
    if len(evals) < 2:
        return
    xs = [b for b, _ in evals]
    series = [
        ([e["test_reconstruction"]["mse"] for _, e in evals], "Test recon MSE (posterior mean)"),
        ([e["fid"] for _, e in evals], "FID (10k generated vs CIFAR-10 test)"),
        ([e["latent"]["active_units"] for _, e in evals], "Active latent units"),
        ([e["test_reconstruction"]["kl"] for _, e in evals], "Test KL [nats]"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (ys, title) in zip(axes.flat, series):
        ax.plot(xs, ys, marker="o", color="C0")
        ax.set_xscale("log")
        ax.set_xlabel("β (KL weight)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("β-VAE ablation (latent dim=128, 25 epochs)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig_beta_ablation.png")

    rows = [_metric_row(f"beta_{b:g}") for b in betas]
    _write_csv(rows, TABLE_DIR / "beta_ablation.csv")

    # Sample grids per beta.
    sample_rows = []
    row_labels = []
    for b in betas:
        ckpt = CKPT_DIR / f"beta_{b:g}.pt"
        if not ckpt.exists():
            continue
        model, _ = load_checkpoint_model(str(ckpt), device())
        imgs, _ = generate_samples(model, 8, device=device(), seed=99)
        sample_rows.append(imgs)
        row_labels.append(f"β={b:g}")
    if sample_rows:
        plot_image_grid(
            torch.cat(sample_rows, dim=0), len(sample_rows), 8,
            str(FIG_DIR / "fig_beta_samples.png"),
            title="Samples across β values (8 samples per row)",
            row_labels=row_labels,
        )
        print("[fig] saved fig_beta_samples.png", flush=True)


def fig_latent_ablation():
    zs = [2, 8, 32, 128, 256]
    names = [f"latent_{z}" for z in zs]
    evals = [(z, load_eval(n)) for z, n in zip(zs, names)]
    evals = [(z, e) for z, e in evals if e is not None]
    if len(evals) < 2:
        return
    xs = [z for z, _ in evals]
    series = [
        ([e["test_reconstruction"]["mse"] for _, e in evals], "Test recon MSE"),
        ([e["fid"] for _, e in evals], "FID"),
        ([e["latent"]["active_units"] for _, e in evals], "Active latent units"),
        ([e["inception_score"]["mean"] for _, e in evals], "Inception Score"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (ys, title) in zip(axes.flat, series):
        ax.plot(xs, ys, marker="o", color="C0")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("latent dimension")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Latent dimension ablation (β=1, 25 epochs)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig_latent_ablation.png")

    rows = [_metric_row(f"latent_{z}") for z in zs]
    _write_csv(rows, TABLE_DIR / "latent_ablation.csv")

    sample_rows, row_labels = [], []
    for z in zs:
        ckpt = CKPT_DIR / f"latent_{z}.pt"
        if not ckpt.exists():
            continue
        model, _ = load_checkpoint_model(str(ckpt), device())
        imgs, _ = generate_samples(model, 8, device=device(), seed=99)
        sample_rows.append(imgs)
        row_labels.append(f"d={z}")
    if sample_rows:
        plot_image_grid(
            torch.cat(sample_rows, dim=0), len(sample_rows), 8,
            str(FIG_DIR / "fig_latent_samples.png"),
            title="Samples across latent dimensions (8 samples per row)",
            row_labels=row_labels,
        )
        print("[fig] saved fig_latent_samples.png", flush=True)


# ---------------------------------------------------------------------------
# Conditional VAE figures
# ---------------------------------------------------------------------------
def fig_cvae_samples():
    ckpt = CKPT_DIR / "cvae_z128.pt"
    if not ckpt.exists():
        return
    model, _ = load_checkpoint_model(str(ckpt), device())
    labels = torch.arange(10).repeat_interleave(10)
    imgs, _ = generate_samples(model, 100, device=device(), labels=labels, seed=7)
    plot_image_grid(
        imgs, 10, 10, str(FIG_DIR / "fig_cvae_samples.png"),
        title="CVAE class-conditional samples (10 samples per class row)",
        row_labels=CLASS_NAMES, fontsize=8,
    )
    print("[fig] saved fig_cvae_samples.png", flush=True)


def fig_cvae_interpolation():
    ckpt = CKPT_DIR / "cvae_z128.pt"
    if not ckpt.exists():
        return
    model, _ = load_checkpoint_model(str(ckpt), device())
    _, _, test_set = get_cifar10_datasets(data_dir=str(ROOT / "data"))
    targets = np.asarray(test_set.targets)
    rows, row_labels = [], []
    for cls in [0, 7]:
        idx = np.where(targets == cls)[0]
        x = torch.stack([test_set[int(idx[3])][0], test_set[int(idx[8])][0]])
        y = torch.full((2,), cls, dtype=torch.long, device=device())
        with torch.no_grad():
            mu, _ = model.encode(x.to(device()), y)
            steps = torch.linspace(0, 1, 8, device=device()).view(-1, 1)
            z = (1 - steps) * mu[0:1] + steps * mu[1:2]
            y_steps = torch.full((8,), cls, dtype=torch.long, device=device())
            imgs = torch.sigmoid(model.decode(z, y_steps)).cpu()
        rows.append(imgs)
        row_labels.append(CLASS_NAMES[cls])
    plot_image_grid(
        torch.cat(rows, dim=0), len(rows), 8,
        str(FIG_DIR / "fig_cvae_interpolation.png"),
        title="CVAE within-class latent interpolation (same class condition)",
        row_labels=row_labels,
    )
    print("[fig] saved fig_cvae_interpolation.png", flush=True)


def fig_cvae_label_effect():
    ckpt = CKPT_DIR / "cvae_z128.pt"
    if not ckpt.exists():
        return
    model, _ = load_checkpoint_model(str(ckpt), device())
    torch.manual_seed(3)
    z = torch.randn(2, model.latent_dim)
    rows = []
    with torch.no_grad():
        for i in range(2):
            zz = z[i : i + 1].repeat(10, 1).to(device())
            y = torch.arange(10, device=device())
            rows.append(torch.sigmoid(model.decode(zz, y)).cpu())
    plot_image_grid(
        torch.cat(rows, dim=0), 2, 10,
        str(FIG_DIR / "fig_cvae_label_effect.png"),
        title="Same latent code z, decoded with each class label (0-9)",
        row_labels=["z sample 1", "z sample 2"], col_labels=CLASS_NAMES,
        fontsize=7,
    )
    print("[fig] saved fig_cvae_label_effect.png", flush=True)


# ---------------------------------------------------------------------------
# Comparison figures and tables
# ---------------------------------------------------------------------------
def fig_cgan():
    ckpt = CKPT_DIR / "cgan_z128.pt"
    if not ckpt.exists():
        return
    model, _ = load_checkpoint_model(str(ckpt), device())
    labels = torch.arange(10).repeat_interleave(10)
    imgs, _ = generate_samples(model, 100, device=device(), labels=labels, seed=7)
    plot_image_grid(
        imgs, 10, 10, str(FIG_DIR / "fig_cgan_samples.png"),
        title="Conditional GAN samples (10 samples per class row)",
        row_labels=CLASS_NAMES, fontsize=8,
    )
    print("[fig] saved fig_cgan_samples.png", flush=True)

    # z interpolation with a fixed class label.
    torch.manual_seed(5)
    z1 = torch.randn(1, model.latent_dim)
    z2 = torch.randn(1, model.latent_dim)
    rows, row_labels = [], []
    with torch.no_grad():
        for cls in [0, 7]:
            steps = torch.linspace(0, 1, 8, device=device()).view(-1, 1)
            zz = (1 - steps) * z1.to(device()) + steps * z2.to(device())
            y = torch.full((8,), cls, dtype=torch.long, device=device())
            out = model.generator(zz, y)
            rows.append((out * 0.5 + 0.5).clamp(0, 1).cpu())
            row_labels.append(CLASS_NAMES[cls])
    plot_image_grid(
        torch.cat(rows, dim=0), 2, 8,
        str(FIG_DIR / "fig_cgan_interpolation.png"),
        title="Conditional GAN latent interpolation (fixed class condition)",
        row_labels=row_labels,
    )
    print("[fig] saved fig_cgan_interpolation.png", flush=True)

    run = load_run("cgan_z128")
    if run:
        hist = run["history"]
        ep = [h["epoch"] for h in hist]
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        axes[0].plot(ep, [h["d_loss"] for h in hist], label="D loss")
        axes[0].plot(ep, [h["g_loss"] for h in hist], label="G loss")
        axes[0].set_title("Conditional GAN adversarial losses (hinge)")
        axes[0].set_xlabel("epoch")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)
        axes[1].plot(ep, [h["d_real_acc"] for h in hist], label="D(real) acc")
        axes[1].plot(ep, [h["d_fake_acc"] for h in hist], label="D(fake) acc")
        axes[1].set_title("Discriminator accuracy")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylim(0, 1.05)
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        save_fig(fig, "fig_cgan_loss.png")


def fig_cgan_compare(vae_eval, cvae_eval):
    cgan_eval = load_eval("cgan_z128")
    if cgan_eval is None:
        return
    names = ["VAE", "CVAE", "cGAN"]
    evs = [vae_eval, cvae_eval, cgan_eval]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.5))
    specs = [
        ("fid", [e["fid"] for e in evs], "FID (lower is better)"),
        (
            "is",
            [e["inception_score"]["mean"] for e in evs],
            "Inception Score (higher is better)",
        ),
        (
            "div",
            [e["classifier"]["feature_diversity"] for e in evs],
            "Feature diversity (higher is better)",
        ),
        (
            "conf",
            [e["classifier"]["mean_confidence"] for e in evs],
            "Classifier confidence on samples",
        ),
    ]
    for ax, (key, vals, title) in zip(axes.flat, specs):
        bars = ax.bar(names, vals, color=["C0", "C1", "C2"])
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2, v, f"{v:.3g}",
                ha="center", va="bottom", fontsize=8,
            )
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Unconditional VAE vs CVAE vs conditional GAN", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig_cgan_compare.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    cvae_cls = cvae_eval.get("classifier_blur", cvae_eval["classifier"])
    cgan_cls = cgan_eval.get("classifier_blur", cgan_eval["classifier"])
    cond_acc = [
        cvae_cls["conditional_accuracy"],
        cgan_cls["conditional_accuracy"],
    ]
    bars = axes[0].bar(["CVAE", "cGAN"], cond_acc, color=["C1", "C2"])
    axes[0].axhline(0.1, color="black", linestyle="--", linewidth=1, label="chance (0.1)")
    for b, v in zip(bars, cond_acc):
        axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Conditional accuracy (requested class vs classifier)")
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")

    x = np.arange(10)
    width = 0.38
    acc_cvae = [cvae_cls["per_class_accuracy"][c] for c in CLASS_NAMES]
    acc_cgan = [cgan_cls["per_class_accuracy"][c] for c in CLASS_NAMES]
    axes[1].bar(x - width / 2, acc_cvae, width, label="CVAE", color="C1")
    axes[1].bar(x + width / 2, acc_cgan, width, label="cGAN", color="C2")
    axes[1].axhline(0.1, color="black", linestyle="--", linewidth=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CLASS_NAMES, rotation=45, fontsize=7)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Per-class conditional accuracy")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_cgan_accuracy.png")


def fig_compare():
    vae_eval = load_eval("vae_b1_z128")
    cvae_eval = load_eval("cvae_z128")
    if vae_eval is None or cvae_eval is None:
        return
    cgan_eval = load_eval("cgan_z128")
    rows = [_metric_row("vae_b1_z128"), _metric_row("cvae_z128")]
    if cgan_eval is not None:
        rows.append(_metric_row("cgan_z128"))
    _write_csv(rows, TABLE_DIR / "main_comparison.csv")

    vae, _ = load_checkpoint_model(str(CKPT_DIR / "vae_b1_z128.pt"), device())
    cvae, _ = load_checkpoint_model(str(CKPT_DIR / "cvae_z128.pt"), device())
    imgs_v, _ = generate_samples(vae, 10, device=device(), seed=11)
    labels_c = torch.arange(10)
    imgs_c, _ = generate_samples(
        cvae, 10, device=device(), labels=labels_c, seed=11
    )
    rows_img = [imgs_v, imgs_c]
    row_labels = ["VAE", "CVAE"]
    title = "Top: unconditional VAE samples. Bottom: CVAE samples for classes 0-9."
    if cgan_eval is not None and (CKPT_DIR / "cgan_z128.pt").exists():
        cgan, _ = load_checkpoint_model(str(CKPT_DIR / "cgan_z128.pt"), device())
        imgs_g, _ = generate_samples(
            cgan, 10, device=device(), labels=labels_c, seed=11
        )
        rows_img.append(imgs_g)
        row_labels.append("cGAN")
        title = (
            "Top: unconditional VAE samples. Middle: CVAE for classes 0-9. "
            "Bottom: cGAN for classes 0-9."
        )
    plot_image_grid(
        torch.cat(rows_img, dim=0), len(rows_img), 10,
        str(FIG_DIR / "fig_compare_samples.png"),
        title=title, row_labels=row_labels,
    )
    print("[fig] saved fig_compare_samples.png", flush=True)

    # Metric bars.
    labels = ["VAE", "CVAE"]
    evs = [vae_eval, cvae_eval]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5))
    specs = [
        ([e["fid"] for e in evs], "FID (lower is better)"),
        ([e["inception_score"]["mean"] for e in evs], "Inception Score (higher is better)"),
        ([e["test_reconstruction"]["psnr"] for e in evs], "Test reconstruction PSNR [dB]"),
        ([e["latent"]["active_units"] for e in evs], "Active latent units"),
    ]
    for ax, (vals, title) in zip(axes.flat, specs):
        bars = ax.bar(labels, vals, color=["C0", "C1"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Unconditional VAE vs conditional VAE (50 epochs each)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig_compare_metrics.png")

    # Classifier analysis (prefer blur-robust evaluator for blurry VAE samples).
    vae_cls = vae_eval.get("classifier_blur", vae_eval["classifier"])
    cvae_cls = cvae_eval.get("classifier_blur", cvae_eval["classifier"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(
        CLASS_NAMES, vae_cls["marginal_distribution"], color="C0"
    )
    axes[0].axhline(0.1, color="black", linestyle="--", linewidth=1,
                    label="uniform (0.1)")
    axes[0].set_title(
        f"VAE: classifier predicted class distribution\n"
        f"(marginal entropy {vae_cls['marginal_entropy']:.2f}, "
        f"mean confidence {vae_cls['mean_confidence']:.2f})",
        fontsize=9,
    )
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")

    acc = [cvae_cls["per_class_accuracy"][c] for c in CLASS_NAMES]
    axes[1].bar(CLASS_NAMES, acc, color="C1")
    axes[1].axhline(0.1, color="black", linestyle="--", linewidth=1,
                    label="chance (0.1)")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(
        f"CVAE: per-class conditional accuracy\n"
        f"(overall {cvae_cls['conditional_accuracy']:.3f}, "
        f"confidence {cvae_cls['mean_confidence']:.2f})",
        fontsize=9,
    )
    axes[1].tick_params(axis="x", rotation=45, labelsize=7)
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_class_distribution.png")
    fig_cgan_compare(vae_eval, cvae_eval)
    fig_cgan()


def fig_class_fid():
    entries = [
        ("vae_b1_z128", "VAE (unconditional)"),
        ("cvae_z128", "CVAE (conditional)"),
        ("cgan_z128", "cGAN (conditional)"),
    ]
    loaded = []
    rows = []
    for name, label in entries:
        path = EVAL_DIR / f"{name}_class_fid.json"
        if not path.exists():
            continue
        d = load_json(path)
        loaded.append((label, d))
        rows.append({
            "name": name,
            "label": label,
            "diag_mean": d["diag_mean"],
            "offdiag_mean": d["offdiag_mean"],
            "alignment": d["alignment"],
            "nearest_match_rate": d["nearest_match_rate"],
        })
    if not loaded:
        return
    _write_csv(rows, TABLE_DIR / "class_fid_summary.csv")
    n = len(loaded)
    fig, axes = plt.subplots(1, n, figsize=(5.0 * n, 4.3))
    if n == 1:
        axes = [axes]
    for ax, (label, d) in zip(axes, loaded):
        mat = np.array(d["matrix"])
        im = ax.imshow(np.log10(mat + 1.0), cmap="viridis")
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xticklabels(CLASS_NAMES, rotation=60, ha="right", fontsize=6)
        ax.set_yticklabels(CLASS_NAMES, fontsize=6)
        ax.set_xlabel("real class")
        ax.set_ylabel("generated (requested) class")
        ax.set_title(
            f"{label}\ndiag {d['diag_mean']:.1f} | off-diag {d['offdiag_mean']:.1f} | "
            f"match {d['nearest_match_rate']:.2f}",
            fontsize=8.5,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Class-conditional FID matrix (log10(FID+1); lower on diagonal = control)", fontsize=11)
    fig.tight_layout()
    save_fig(fig, "fig_class_fid.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fig_loss_curves()
    fig_samples_vae()
    fig_reconstructions()
    fig_interpolation()
    fig_latent_traversal()
    fig_active_units()
    fig_latent2_space()
    fig_beta_ablation()
    fig_latent_ablation()
    fig_cvae_samples()
    fig_cvae_interpolation()
    fig_cvae_label_effect()
    fig_compare()
    fig_class_fid()


if __name__ == "__main__":
    main()
