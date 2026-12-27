#!/usr/bin/env python3
"""Train the final ResNet-18 (width 32) models (multiple seeds) for the ensemble.

All model selection is done on the validation split; the test set is not
touched here. Run scripts/evaluate_final.py afterwards with --evaluate-test.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_cifar10
from src.trainer import train_model


def final_config(seed: int, epochs: int) -> dict:
    return {
        # Width-32 ResNet-18 keeps the residual architecture while cutting
        # parameters/compute ~4x (2.80M vs 11.17M), which fits the GPU budget
        # of this assignment and leaves room for multi-seed ensemble training.
        "arch": "resnet18_w32",
        "kernel_size": 3,
        "channels": (32, 64, 128),
        "blocks_per_stage": 2,
        "norm": "batch",
        "dropout": 0.0,
        "resnet_width": None,
        "resnet_blocks": None,
        "optimizer": "sgd",
        "lr": 0.1,
        "momentum": 0.9,
        "nesterov": True,
        "weight_decay": 5e-4,
        "label_smoothing": 0.1,
        "mixup_alpha": 0.2,
        "epochs": epochs,
        "batch_size": 128,
        "seed": seed,
        "augment": "basic",
        "cutout_size": 16,
        "lr_schedule": "cosine",
        "lr_min": 0.0,
        "warmup_epochs": 2,
        "early_stop_patience": 0,
        "grad_clip": 0.0,
        "num_workers": 4,
        "device": "auto",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",") if value.strip() != ""]
    raw = load_cifar10(args.data_dir)
    for seed in seeds:
        checkpoint = ROOT / "checkpoints" / f"final_seed{seed}.pt"
        result_path = ROOT / "results" / "final" / f"seed{seed}.json"
        if checkpoint.exists() and result_path.exists() and not args.force:
            print(f"[skip] final seed {seed} (exists)")
            continue
        print(f"[final] training ResNet-18 seed={seed} epochs={args.epochs}", flush=True)
        train_model(
            final_config(seed, args.epochs),
            raw=raw,
            evaluate_test=False,
            checkpoint_path=checkpoint,
            result_path=result_path,
            verbose=True,
            log_every=10,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
