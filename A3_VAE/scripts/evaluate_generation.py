#!/usr/bin/env python3
"""Evaluate a trained VAE/CVAE: ELBO, reconstruction, FID, IS, latent usage and
(optionally) classifier-based conditional quality.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import SmallCNN
from src.data import CLASS_NAMES, get_cifar10_datasets
from src.eval_utils import encode_loader, generate_samples, load_checkpoint_model
from src.losses import vae_loss
from src.metrics import (
    InceptionEvaluator,
    feature_diversity,
    frechet_distance,
    inception_score,
    mean_cov,
    psnr_per_image,
    ssim,
)
from src.utils import ensure_dir, load_json, save_json


@torch.no_grad()
def reconstruction_metrics(model, loader, device, beta: float = 1.0):
    sums = {
        "elbo": 0.0,
        "objective": 0.0,
        "recon": 0.0,
        "kl": 0.0,
        "mse": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
    }
    n = 0
    conditional = model.conditional
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, mu, logvar, _ = model(x, y if conditional else None)
        loss, parts = vae_loss(logits, x, mu, logvar, beta=1.0)
        x_hat = torch.sigmoid(model.decode(mu, y if conditional else None))
        mse = F.mse_loss(x_hat, x, reduction="none").mean()
        psnr, _ = psnr_per_image(x, x_hat)
        ssim_val = ssim(x, x_hat)
        bs = x.size(0)
        sums["elbo"] += (parts["recon"] + parts["kl"]).item() * bs
        sums["objective"] += (parts["recon"] + beta * parts["kl"]).item() * bs
        sums["recon"] += parts["recon"].item() * bs
        sums["kl"] += parts["kl"].item() * bs
        sums["mse"] += mse.item() * bs
        sums["psnr"] += psnr.item() * bs
        sums["ssim"] += ssim_val.item() * bs
        n += bs
    return {k: v / max(1, n) for k, v in sums.items()} | {"n": n}


@torch.no_grad()
def latent_stats(model, loader, device, threshold: float = 0.01):
    enc = encode_loader(model, loader, device)
    mu, logvar = enc["mu"], enc["logvar"]
    kl_per_dim = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(dim=0)
    var_per_dim = mu.var(dim=0, unbiased=False)
    active = var_per_dim > threshold
    return {
        "active_units": int(active.sum().item()),
        "active_ratio": float(active.float().mean().item()),
        "threshold": threshold,
        "latent_dim": int(mu.shape[1]),
        "kl_per_dim": kl_per_dim.tolist(),
        "var_per_dim": var_per_dim.tolist(),
        "mean_kl_per_dim": float(kl_per_dim.mean().item()),
    }


@torch.no_grad()
def classifier_analysis(
    model,
    classifier,
    images: torch.Tensor,
    labels: torch.Tensor | None,
    features: torch.Tensor,
    device,
    batch_size: int = 256,
):
    classifier.eval()
    probs_list, feats_list = [], []
    for start in range(0, images.shape[0], batch_size):
        x = images[start : start + batch_size].to(device)
        f = classifier.forward_features(x)
        p = F.softmax(classifier.fc(f), dim=1)
        probs_list.append(p.cpu())
        feats_list.append(f.cpu())
    probs = torch.cat(probs_list, dim=0)
    pred = probs.argmax(dim=1)
    confidence = probs.max(dim=1).values
    entropy = -(probs * (probs.clamp_min(1e-10).log())).sum(dim=1)
    counts = torch.bincount(pred, minlength=10).float()
    marginal = counts / counts.sum()
    marginal_entropy = float(
        -(marginal * marginal.clamp_min(1e-10).log()).sum().item()
    )

    result = {
        "mean_confidence": float(confidence.mean().item()),
        "mean_entropy": float(entropy.mean().item()),
        "marginal_entropy": marginal_entropy,
        "marginal_distribution": marginal.tolist(),
        "coverage_gt_1pct": int((marginal > 0.01).sum().item()),
        "conditional": bool(model.conditional),
        "feature_diversity": feature_diversity(features),
    }
    if model.conditional and labels is not None:
        labels = labels.long()
        correct = (pred == labels).float()
        per_class_acc = {}
        for c in range(10):
            mask = labels == c
            if mask.any():
                per_class_acc[CLASS_NAMES[c]] = float(correct[mask].mean().item())
        result["conditional_accuracy"] = float(correct.mean().item())
        result["per_class_accuracy"] = per_class_acc
        result["requested_distribution"] = (
            torch.bincount(labels, minlength=10).float() / labels.numel()
        ).tolist()
        # Within-class diversity in Inception feature space.
        within = []
        if features.shape[0] % 10 == 0:
            per = features.shape[0] // 10
            for c in range(10):
                fc = features[c * per : (c + 1) * per]
                if fc.shape[0] >= 10:
                    within.append(feature_diversity(fc, n_pairs=1000, seed=c))
            if within:
                result["within_class_diversity"] = float(np.mean(within))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--num-samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--classifier-checkpoint", default="checkpoints/cifar_classifier.pt")
    p.add_argument(
        "--classifier-checkpoint-blur",
        default="checkpoints/cifar_classifier_blur.pt",
    )
    p.add_argument("--cache-dir", default="results/cache")
    p.add_argument("--output", default=None)
    p.add_argument("--skip-fid", action="store_true")
    p.add_argument("--skip-recon", action="store_true")
    args = p.parse_args(argv)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    name = args.name or Path(args.checkpoint).stem
    output = args.output or f"results/eval/{name}.json"
    start_time = time.time()

    model, ckpt = load_checkpoint_model(args.checkpoint, device)
    config = ckpt["config"]
    beta = float(config.get("beta", 1.0))

    _, val_set, test_set = get_cifar10_datasets(
        data_dir=args.data_dir, val_size=args.val_size, split_seed=args.split_seed
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    result = {
        "name": name,
        "checkpoint": args.checkpoint,
        "config": config,
        "num_params": int(sum(p_.numel() for p_ in model.parameters())),
        "num_samples": args.num_samples,
    }

    if not args.skip_recon:
        result["test_reconstruction"] = reconstruction_metrics(
            model, test_loader, device, beta=beta
        )
        print("[eval] recon:", result["test_reconstruction"], flush=True)
    result["latent"] = latent_stats(model, val_loader, device)
    print(
        f"[eval] active units {result['latent']['active_units']}/"
        f"{result['latent']['latent_dim']}",
        flush=True,
    )

    # Generate samples (class-balanced for conditional models).
    images, labels = generate_samples(
        model, args.num_samples, device=device, seed=args.seed
    )
    print(f"[eval] generated {images.shape[0]} samples", flush=True)

    if not args.skip_fid:
        inception = InceptionEvaluator(device=device)
        ensure_dir(Path(args.cache_dir) / "dummy")
        cache_path = Path(args.cache_dir) / "cifar10_test_inception.npz"
        if cache_path.exists():
            cache = np.load(cache_path)
            real_mu = torch.from_numpy(cache["mu"])
            real_cov = torch.from_numpy(cache["cov"])
            real_is_mean = float(cache["is_mean"])
            real_is_std = float(cache["is_std"])
        else:
            real_images = torch.stack([x for x, _ in test_set], dim=0)
            real_feats, real_logits = inception.extract(
                real_images, return_logits=True
            )
            real_mu, real_cov = mean_cov(real_feats, device=device)
            real_is_mean, real_is_std = inception_score(real_logits)
            np.savez_compressed(
                cache_path,
                mu=real_mu.cpu().numpy(),
                cov=real_cov.cpu().numpy(),
                is_mean=real_is_mean,
                is_std=real_is_std,
            )
            del real_feats, real_logits, real_images
        gen_feats, gen_logits = inception.extract(images, return_logits=True)
        gen_mu, gen_cov = mean_cov(gen_feats, device=device)
        fid = frechet_distance(real_mu, real_cov, gen_mu, gen_cov)
        gen_is_mean, gen_is_std = inception_score(gen_logits)
        result["fid"] = float(fid)
        result["inception_score"] = {
            "mean": gen_is_mean,
            "std": gen_is_std,
            "real_mean": real_is_mean,
            "real_std": real_is_std,
        }
        result["inception_diversity"] = feature_diversity(gen_feats)
        print(
            f"[eval] FID {fid:.2f}  IS {gen_is_mean:.3f}+-{gen_is_std:.3f} "
            f"(real IS {real_is_mean:.3f})",
            flush=True,
        )
    else:
        gen_feats = None

    # Classifier-based analysis (clean-trained classifier and blur-robust classifier).
    for key, path_str in [
        ("classifier", args.classifier_checkpoint),
        ("classifier_blur", args.classifier_checkpoint_blur),
    ]:
        cls_path = Path(path_str)
        if not cls_path.exists():
            print(f"[eval] classifier checkpoint not found at {cls_path}, skipped")
            continue
        cls_ckpt = torch.load(cls_path, map_location="cpu", weights_only=False)
        classifier = SmallCNN().to(device)
        classifier.load_state_dict(cls_ckpt["model_state"])
        classifier.eval()
        if gen_feats is None:
            inception = InceptionEvaluator(device=device)
            gen_feats = inception.extract(images)
        result[key] = classifier_analysis(
            model,
            classifier,
            images,
            labels,
            gen_feats,
            device,
            batch_size=args.batch_size,
        )
        if "conditional_accuracy" in result[key]:
            print(
                f"[eval] {key} conditional accuracy "
                f"{result[key]['conditional_accuracy']:.4f}",
                flush=True,
            )
        else:
            print(
                f"[eval] {key} predicted marginal entropy "
                f"{result[key]['marginal_entropy']:.4f}",
                flush=True,
            )

    result["elapsed_sec"] = time.time() - start_time
    save_json(result, output)
    print(f"[eval] saved to {output} ({result['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
