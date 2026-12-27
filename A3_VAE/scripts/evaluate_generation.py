#!/usr/bin/env python3
"""Evaluate a trained simple VAE/CVAE: ELBO, reconstruction metrics and
classifier-based semantic accuracy.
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
from src.eval_utils import generate_samples, load_checkpoint_model
from src.losses import vae_loss
from src.metrics import psnr_per_image, ssim
from src.utils import save_json


@torch.no_grad()
def reconstruction_metrics(model, loader, device):
    sums = {
        "elbo": 0.0,
        "recon": 0.0,
        "kl": 0.0,
        "mse": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
    }
    n = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, mu, logvar, _ = model(x, y)
        loss, parts = vae_loss(logits, x, mu, logvar)
        x_hat = torch.sigmoid(model.decode(mu, y if model.conditional else None))
        mse = F.mse_loss(x_hat, x, reduction="none").mean()
        psnr, _ = psnr_per_image(x, x_hat)
        ssim_val = ssim(x, x_hat)
        bs = x.size(0)
        sums["elbo"] += loss.item() * bs
        sums["recon"] += parts["recon"].item() * bs
        sums["kl"] += parts["kl"].item() * bs
        sums["mse"] += mse.item() * bs
        sums["psnr"] += psnr.item() * bs
        sums["ssim"] += ssim_val.item() * bs
        n += bs
    return {k: v / max(1, n) for k, v in sums.items()} | {"n": n}


@torch.no_grad()
def classifier_analysis(model, classifier, images, labels, device, batch_size=256):
    classifier.eval()
    probs_list = []
    for start in range(0, images.shape[0], batch_size):
        x = images[start : start + batch_size].to(device)
        probs_list.append(F.softmax(classifier(x), dim=1).cpu())
    probs = torch.cat(probs_list, dim=0)
    pred = probs.argmax(dim=1)
    confidence = probs.max(dim=1).values
    entropy = -(probs * probs.clamp_min(1e-10).log()).sum(dim=1)
    counts = torch.bincount(pred, minlength=10).float()
    marginal = counts / counts.sum()
    marginal_entropy = float(
        -(marginal * marginal.clamp_min(1e-10).log()).sum().item()
    )
    result = {
        "conditional": bool(model.conditional),
        "mean_confidence": float(confidence.mean().item()),
        "mean_entropy": float(entropy.mean().item()),
        "marginal_entropy": marginal_entropy,
        "marginal_distribution": marginal.tolist(),
        "coverage_gt_1pct": int((marginal > 0.01).sum().item()),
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
    p.add_argument(
        "--classifier-checkpoint",
        default="checkpoints/cifar_classifier_blur.pt",
    )
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    name = args.name or Path(args.checkpoint).stem
    output = args.output or f"results/eval/{name}.json"
    start = time.time()

    model, ckpt = load_checkpoint_model(args.checkpoint, device)
    _, _, test_set = get_cifar10_datasets(
        data_dir=args.data_dir, val_size=args.val_size, split_seed=args.split_seed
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
        "config": ckpt["config"],
        "num_params": int(sum(p_.numel() for p_ in model.parameters())),
        "num_samples": args.num_samples,
    }
    result["test_reconstruction"] = reconstruction_metrics(model, test_loader, device)
    print("[eval] recon:", result["test_reconstruction"], flush=True)

    images, labels = generate_samples(model, args.num_samples, device=device, seed=args.seed)
    print(f"[eval] generated {images.shape[0]} samples", flush=True)
    cls_path = Path(args.classifier_checkpoint)
    if cls_path.exists():
        cls_ckpt = torch.load(cls_path, map_location="cpu", weights_only=False)
        classifier = SmallCNN().to(device)
        classifier.load_state_dict(cls_ckpt["model_state"])
        classifier.eval()
        result["classifier"] = classifier_analysis(
            model, classifier, images, labels, device, batch_size=args.batch_size
        )
        if "conditional_accuracy" in result["classifier"]:
            print(
                f"[eval] conditional accuracy "
                f"{result['classifier']['conditional_accuracy']:.4f}",
                flush=True,
            )
        else:
            print(
                f"[eval] predicted marginal entropy "
                f"{result['classifier']['marginal_entropy']:.4f}",
                flush=True,
            )
    result["elapsed_sec"] = time.time() - start
    save_json(result, output)
    print(f"[eval] saved to {output} ({result['elapsed_sec']:.1f}s)")


if __name__ == "__main__":
    main()
