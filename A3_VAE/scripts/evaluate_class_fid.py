#!/usr/bin/env python3
"""Class-conditional FID matrix: does generated class c match real class c?

For each model, generate 1000 images per requested class c, extract Inception
features, and compute FID against 1000 real test images of every class r.
A class-controllable model should have much lower FID on the diagonal (r=c)
than off-diagonal. This avoids the classifier's bias on blurry images.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES, get_cifar10_datasets
from src.eval_utils import generate_samples, load_checkpoint_model
from src.metrics import InceptionEvaluator, frechet_distance, mean_cov
from src.utils import ensure_dir, save_json


def get_real_class_stats(inception, test_set, device, cache_path: Path):
    if cache_path.exists():
        d = np.load(cache_path)
        feats = torch.from_numpy(d["features"])
        labels = torch.from_numpy(d["labels"])
    else:
        images = torch.stack([x for x, _ in test_set], dim=0)
        labels = torch.tensor([y for _, y in test_set], dtype=torch.long)
        feats = inception.extract(images)
        np.savez_compressed(
            cache_path, features=feats.numpy().astype(np.float32), labels=labels.numpy()
        )
    stats = {}
    for c in range(10):
        idx = torch.where(labels == c)[0]
        mu, cov = mean_cov(feats[idx], device=device)
        stats[c] = (mu, cov)
    return stats


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--per-class", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--device", default=None)
    p.add_argument("--cache-dir", default="results/cache")
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_checkpoint_model(args.checkpoint, device)
    inception = InceptionEvaluator(device=device)
    _, _, test_set = get_cifar10_datasets(data_dir=args.data_dir)
    ensure_dir(Path(args.cache_dir) / "x")
    real_stats = get_real_class_stats(
        inception,
        test_set,
        device,
        Path(args.cache_dir) / "cifar10_test_inception_features.npz",
    )

    n_total = args.per_class * 10
    labels = torch.arange(10).repeat_interleave(args.per_class)
    images, _ = generate_samples(model, n_total, device=device, labels=labels, seed=args.seed)
    print(f"[class-fid] generated {n_total} samples for {args.name}", flush=True)
    gen_feats = inception.extract(images)

    matrix = np.zeros((10, 10))
    for c in range(10):
        fc = gen_feats[c * args.per_class : (c + 1) * args.per_class]
        mu_c, cov_c = mean_cov(fc, device=device)
        for r in range(10):
            mu_r, cov_r = real_stats[r]
            matrix[c, r] = frechet_distance(mu_c, cov_c, mu_r, cov_r)

    diag = np.diag(matrix)
    off = matrix[~np.eye(10, dtype=bool)]
    nearest = np.argmin(matrix, axis=1)
    result = {
        "name": args.name,
        "matrix": matrix.tolist(),
        "diag_mean": float(diag.mean()),
        "offdiag_mean": float(off.mean()),
        "alignment": float(off.mean() - diag.mean()),
        "nearest_match_rate": float((nearest == np.arange(10)).mean()),
        "nearest_classes": [CLASS_NAMES[i] for i in nearest],
    }
    output = args.output or str(ROOT / "results" / "eval" / f"{args.name}_class_fid.json")
    save_json(result, output)

    table_path = ROOT / "results" / "tables" / "class_fid" / f"{args.name}.csv"
    ensure_dir(table_path)
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["generated_class"] + [f"real_{c}" for c in CLASS_NAMES])
        for c in range(10):
            writer.writerow([CLASS_NAMES[c]] + [f"{v:.2f}" for v in matrix[c]])
    print(
        f"[class-fid] {args.name}: diag {diag.mean():.1f} offdiag {off.mean():.1f} "
        f"align {off.mean()-diag.mean():.1f} match {result['nearest_match_rate']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
