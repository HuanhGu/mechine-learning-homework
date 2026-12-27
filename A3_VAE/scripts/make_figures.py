#!/usr/bin/env python3
"""Generate report figures and summary table for the simple VAE/CVAE experiment."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES, get_cifar10_datasets
from src.eval_utils import generate_samples, load_checkpoint_model
from src.plotting import plot_image_grid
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


def fig_loss_curves():
    run = load_run("vae")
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
            ax.plot(epochs, [h["train"][key] for h in hist], label="train", color="C0")
            ax.plot(epochs, [h["val"][key] for h in hist], label="val", color="C1")
        ax.axvline(run["best_epoch"], color="gray", linestyle="--", linewidth=1,
                   label=f"best epoch ({run['best_epoch']})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(
        f"Simple VAE training curves (latent dim=64, {run['num_params']/1e6:.2f}M params)",
        fontsize=12,
    )
    fig.tight_layout()
    save_fig(fig, "fig_loss_curves.png")


def fig_samples_vae():
    model, _ = load_checkpoint_model(str(CKPT_DIR / "vae.pt"), device())
    images, _ = generate_samples(model, 100, device=device(), seed=123)
    plot_image_grid(
        images, 10, 10, str(FIG_DIR / "fig_samples_vae.png"),
        title="Unconditional VAE samples from prior z ~ N(0, I)", dpi=150,
    )
    print("[fig] saved fig_samples_vae.png", flush=True)


def fig_reconstructions():
    model, _ = load_checkpoint_model(str(CKPT_DIR / "vae.pt"), device())
    _, _, test_set = get_cifar10_datasets(data_dir=str(ROOT / "data"))
    targets = np.asarray(test_set.targets)
    indices = [int(np.where(targets == c)[0][0]) for c in range(10)]
    real = torch.stack([test_set[i][0] for i in indices])
    labels = torch.tensor([test_set[i][1] for i in indices])
    with torch.no_grad():
        recon = model.reconstruct(
            real.to(device()), labels.to(device()) if model.conditional else None
        ).cpu()
    grid = torch.cat([real, recon], dim=0)
    ev = load_eval("vae")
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


def fig_cvae_samples():
    ckpt = CKPT_DIR / "cvae.pt"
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


def fig_compare_samples():
    vae_eval = load_eval("vae")
    cvae_eval = load_eval("cvae")
    if vae_eval is None or cvae_eval is None:
        return
    vae, _ = load_checkpoint_model(str(CKPT_DIR / "vae.pt"), device())
    cvae, _ = load_checkpoint_model(str(CKPT_DIR / "cvae.pt"), device())
    imgs_v, _ = generate_samples(vae, 10, device=device(), seed=11)
    imgs_c, _ = generate_samples(
        cvae, 10, device=device(), labels=torch.arange(10), seed=11
    )
    plot_image_grid(
        torch.cat([imgs_v, imgs_c], dim=0), 2, 10,
        str(FIG_DIR / "fig_compare_samples.png"),
        title="Top: unconditional VAE samples. Bottom: CVAE samples for classes 0-9.",
        row_labels=["VAE", "CVAE"],
    )
    print("[fig] saved fig_compare_samples.png", flush=True)


def fig_compare_metrics():
    vae_eval = load_eval("vae")
    cvae_eval = load_eval("cvae")
    if vae_eval is None or cvae_eval is None:
        return
    rows = []
    for name, ev in [("vae", vae_eval), ("cvae", cvae_eval)]:
        r = ev["test_reconstruction"]
        cls = ev.get("classifier", {})
        rows.append({
            "name": name,
            "model": ev["config"]["model"],
            "latent_dim": ev["config"]["latent_dim"],
            "params": ev["num_params"],
            "test_elbo": r["elbo"],
            "test_recon": r["recon"],
            "test_kl": r["kl"],
            "test_mse": r["mse"],
            "test_psnr": r["psnr"],
            "test_ssim": r["ssim"],
            "cond_acc": cls.get("conditional_accuracy", ""),
            "confidence": cls.get("mean_confidence", ""),
            "marginal_entropy": cls.get("marginal_entropy", ""),
            "coverage": cls.get("coverage_gt_1pct", ""),
        })
    ensure_dir(TABLE_DIR / "x")
    with open(TABLE_DIR / "main_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    print(f"[table] saved {TABLE_DIR / 'main_comparison.csv'}", flush=True)

    labels = ["VAE", "CVAE"]
    evs = [vae_eval, cvae_eval]
    vae_acc = 0.1
    cvae_acc = cvae_eval.get("classifier", {}).get("conditional_accuracy", 0.0)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    specs = [
        ([e["test_reconstruction"]["psnr"] for e in evs], "Test reconstruction PSNR [dB]"),
        ([e["test_reconstruction"]["ssim"] for e in evs], "Test reconstruction SSIM"),
        ([vae_acc, cvae_acc], "Conditional accuracy (chance = 0.10)"),
    ]
    colors = ["C0", "C1"]
    for ax, (vals, title) in zip(axes, specs):
        bars = ax.bar(labels, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Unconditional VAE vs conditional VAE (50 epochs each)", fontsize=12)
    fig.tight_layout()
    save_fig(fig, "fig_compare_metrics.png")


def fig_class_distribution():
    vae_eval = load_eval("vae")
    cvae_eval = load_eval("cvae")
    if vae_eval is None or cvae_eval is None:
        return
    vae_cls = vae_eval.get("classifier", {})
    cvae_cls = cvae_eval.get("classifier", {})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].bar(CLASS_NAMES, vae_cls.get("marginal_distribution", [0] * 10), color="C0")
    axes[0].axhline(0.1, color="black", linestyle="--", linewidth=1, label="uniform (0.1)")
    axes[0].set_title(
        f"VAE: classifier predicted class distribution\n"
        f"(marginal entropy {vae_cls.get('marginal_entropy', 0):.2f}, "
        f"mean confidence {vae_cls.get('mean_confidence', 0):.2f})",
        fontsize=9,
    )
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    axes[0].legend(fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")

    per_class = cvae_cls.get("per_class_accuracy", {})
    acc = [per_class.get(c, 0.0) for c in CLASS_NAMES]
    axes[1].bar(CLASS_NAMES, acc, color="C1")
    axes[1].axhline(0.1, color="black", linestyle="--", linewidth=1, label="chance (0.1)")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(
        f"CVAE: per-class conditional accuracy\n"
        f"(overall {cvae_cls.get('conditional_accuracy', 0):.3f}, "
        f"confidence {cvae_cls.get('mean_confidence', 0):.2f})",
        fontsize=9,
    )
    axes[1].tick_params(axis="x", rotation=45, labelsize=7)
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    save_fig(fig, "fig_class_distribution.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fig_loss_curves()
    fig_samples_vae()
    fig_reconstructions()
    fig_cvae_samples()
    fig_compare_samples()
    fig_compare_metrics()
    fig_class_distribution()


if __name__ == "__main__":
    main()
