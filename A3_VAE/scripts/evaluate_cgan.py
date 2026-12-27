#!/usr/bin/env python3
"""Evaluate a trained conditional GAN: FID, IS, diversity and classifier metrics."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import SmallCNN
from src.data import get_cifar10_datasets
from src.eval_utils import generate_samples, load_checkpoint_model
from src.metrics import (
    InceptionEvaluator,
    feature_diversity,
    frechet_distance,
    inception_score,
    mean_cov,
)
from src.utils import ensure_dir, save_json
from scripts.evaluate_generation import classifier_analysis


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="checkpoints/cgan_z128.pt")
    p.add_argument("--name", default=None)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--num-samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default=None)
    p.add_argument("--classifier-checkpoint", default="checkpoints/cifar_classifier.pt")
    p.add_argument(
        "--classifier-checkpoint-blur",
        default="checkpoints/cifar_classifier_blur.pt",
    )
    p.add_argument("--cache-dir", default="results/cache")
    p.add_argument("--output", default=None)
    p.add_argument("--skip-fid", action="store_true")
    args = p.parse_args(argv)

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    name = args.name or Path(args.checkpoint).stem
    output = args.output or f"results/eval/{name}.json"
    start = time.time()
    model, ckpt = load_checkpoint_model(args.checkpoint, device)
    config = ckpt["config"]
    result = {
        "name": name,
        "checkpoint": args.checkpoint,
        "config": config,
        "num_params": int(sum(p_.numel() for p_ in model.parameters())),
        "num_samples": args.num_samples,
    }

    images, labels = generate_samples(
        model, args.num_samples, device=device, seed=args.seed
    )
    print(f"[eval cgan] generated {images.shape[0]} samples", flush=True)
    gen_feats = None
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
            _, _, test_set = get_cifar10_datasets(
                data_dir=args.data_dir,
                val_size=args.val_size,
                split_seed=args.split_seed,
            )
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
        gen_feats, gen_logits = inception.extract(images, return_logits=True)
        gen_mu, gen_cov = mean_cov(gen_feats, device=device)
        result["fid"] = frechet_distance(real_mu, real_cov, gen_mu, gen_cov)
        is_mean, is_std = inception_score(gen_logits)
        result["inception_score"] = {
            "mean": is_mean,
            "std": is_std,
            "real_mean": real_is_mean,
            "real_std": real_is_std,
        }
        result["inception_diversity"] = feature_diversity(gen_feats)
        print(
            f"[eval cgan] FID {result['fid']:.2f} IS {is_mean:.3f}+-{is_std:.3f}",
            flush=True,
        )

    for key, path_str in [
        ("classifier", args.classifier_checkpoint),
        ("classifier_blur", args.classifier_checkpoint_blur),
    ]:
        cls_path = Path(path_str)
        if not cls_path.exists():
            continue
        cls_ckpt = torch.load(cls_path, map_location="cpu", weights_only=False)
        classifier = SmallCNN().to(device)
        classifier.load_state_dict(cls_ckpt["model_state"])
        classifier.eval()
        if gen_feats is None:
            inception = InceptionEvaluator(device=device)
            gen_feats = inception.extract(images)
        result[key] = classifier_analysis(
            model, classifier, images, labels, gen_feats, device,
            batch_size=args.batch_size,
        )
        print(
            f"[eval cgan] {key} conditional accuracy "
            f"{result[key]['conditional_accuracy']:.4f}",
            flush=True,
        )
    result["elapsed_sec"] = time.time() - start
    save_json(result, output)
    print(f"[eval cgan] saved {output}")


if __name__ == "__main__":
    main()
