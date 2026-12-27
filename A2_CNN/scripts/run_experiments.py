#!/usr/bin/env python3
"""Run validation-only experiments by launching train.py workers.

The official test set is never evaluated here; it is reserved for the final
model evaluation via scripts/evaluate_final.py / train.py --evaluate-test.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "train.py"

BASE_CONFIG: dict[str, Any] = {
    "arch": "simplecnn",
    "kernel_size": 3,
    "channels": [32, 64, 128],
    "blocks_per_stage": 2,
    "norm": "batch",
    "dropout": 0.0,
    "resnet_width": None,
    "resnet_blocks": None,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 1e-4,
    "label_smoothing": 0.0,
    "mixup_alpha": 0.0,
    "epochs": 20,
    "batch_size": 128,
    "seed": 0,
    "augment": "basic",
    "cutout_size": 16,
    "lr_schedule": "constant",
    "lr_min": 0.0,
    "warmup_epochs": 0,
    "early_stop_patience": 0,
    "grad_clip": 0.0,
    "num_workers": 4,
}


def make_config(**overrides: Any) -> dict[str, Any]:
    config = dict(BASE_CONFIG)
    config.update(overrides)
    return config


def run(name: str, checkpoint: str | None = None, **overrides: Any) -> tuple[str, dict[str, Any], str | None]:
    return name, make_config(**overrides), checkpoint


def define_studies() -> dict[str, list[tuple[str, dict[str, Any], str | None]]]:
    """Return study name -> list of (run name, config, checkpoint path)."""
    return {
        # Depth / architecture comparison: deeper CNNs and residual networks.
        "architecture": [
            run("simplecnn_1block", arch="simplecnn", blocks_per_stage=1,
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                lr_schedule="cosine", epochs=20),
            run("simplecnn_2block", arch="simplecnn", blocks_per_stage=2,
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                lr_schedule="cosine", epochs=20),
            run("resnet18_w32", arch="resnet18_w32",
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                lr_schedule="cosine", epochs=20),
            run("resnet18", arch="resnet18",
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                lr_schedule="cosine", epochs=20),
        ],
        # Normalization layer ablation.
        "normalization": [
            run("batch", norm="batch", dropout=0.2),
            run("group", norm="group", dropout=0.2),
            run("layer", norm="layer", dropout=0.2),
            run("none", norm="none", dropout=0.2),
        ],
        # Dropout ablation without augmentation to expose overfitting.
        "dropout": [
            run("dropout_0.0", dropout=0.0, augment="none", epochs=35),
            run("dropout_0.2", dropout=0.2, augment="none", epochs=35),
            run("dropout_0.4", dropout=0.4, augment="none", epochs=35),
        ],
        # Bonus 2: kernel size comparison (checkpoints saved for visualization).
        "kernel_size": [
            run("k1", kernel_size=1, dropout=0.2, epochs=25,
                checkpoint="checkpoints/kernel_k1.pt"),
            run("k3", kernel_size=3, dropout=0.2, epochs=25,
                checkpoint="checkpoints/kernel_k3.pt"),
            run("k5", kernel_size=5, dropout=0.2, epochs=25,
                checkpoint="checkpoints/kernel_k5.pt"),
            run("k7", kernel_size=7, dropout=0.2, epochs=25,
                checkpoint="checkpoints/kernel_k7.pt"),
        ],
        # Augmentation / regularization (Bonus 1 & 3).
        # No dropout here so that the effect of data augmentation is isolated.
        "augmentation": [
            run("none", augment="none", dropout=0.0,
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                lr_schedule="cosine", epochs=30,
                checkpoint="checkpoints/aug_none.pt"),
            run("basic", augment="basic", dropout=0.0,
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                lr_schedule="cosine", epochs=30),
            run("cutout", augment="cutout", dropout=0.0,
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                lr_schedule="cosine", epochs=30,
                checkpoint="checkpoints/aug_cutout.pt"),
            run("cutout_ls", augment="cutout", dropout=0.0,
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                label_smoothing=0.1, lr_schedule="cosine", epochs=30,
                checkpoint="checkpoints/aug_cutout_ls.pt"),
            run("mixup", augment="basic", dropout=0.0,
                optimizer="adamw", lr=1e-3, weight_decay=5e-4,
                mixup_alpha=0.2, lr_schedule="cosine", epochs=30,
                checkpoint="checkpoints/aug_mixup.pt"),
        ],
    }


def build_command(
    config: dict[str, Any],
    result_path: Path,
    checkpoint_path: str | None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--arch", str(config["arch"]),
        "--kernel-size", str(config["kernel_size"]),
        "--channels", ",".join(str(c) for c in config["channels"]),
        "--blocks-per-stage", str(config["blocks_per_stage"]),
        "--norm", str(config["norm"]),
        "--dropout", str(config["dropout"]),
        "--optimizer", str(config["optimizer"]),
        "--lr", str(config["lr"]),
        "--momentum", str(config["momentum"]),
        "--weight-decay", str(config["weight_decay"]),
        "--label-smoothing", str(config["label_smoothing"]),
        "--mixup-alpha", str(config["mixup_alpha"]),
        "--epochs", str(config["epochs"]),
        "--batch-size", str(config["batch_size"]),
        "--seed", str(config["seed"]),
        "--augment", str(config["augment"]),
        "--cutout-size", str(config["cutout_size"]),
        "--lr-schedule", str(config["lr_schedule"]),
        "--lr-min", str(config["lr_min"]),
        "--warmup-epochs", str(config["warmup_epochs"]),
        "--early-stop-patience", str(config["early_stop_patience"]),
        "--grad-clip", str(config["grad_clip"]),
        "--num-workers", str(config["num_workers"]),
        "--save-result", str(result_path),
        "--log-every", "5",
        "--quiet",
    ]
    if config.get("resnet_width") is not None:
        cmd += ["--resnet-width", str(config["resnet_width"])]
    if config.get("resnet_blocks") is not None:
        cmd += [
            "--resnet-blocks",
            ",".join(str(b) for b in config["resnet_blocks"]),
        ]
    if not config.get("nesterov", True):
        cmd.append("--no-nesterov")
    if checkpoint_path is not None:
        cmd += ["--save-checkpoint", str(ROOT / checkpoint_path)]
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        default="all",
        help="study name, comma-separated names, or 'all'",
    )
    parser.add_argument("--only", default=None, help="comma-separated run names")
    parser.add_argument("--force", action="store_true", help="re-run existing results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    studies = define_studies()
    names = list(studies) if args.study == "all" else [
        name.strip() for name in args.study.split(",") if name.strip()
    ]
    for name in names:
        if name not in studies:
            raise SystemExit(f"Unknown study '{name}', choices: {', '.join(studies)}")
    only = set(args.only.split(",")) if args.only else None
    result_root = ROOT / "results" / "studies"
    log_root = ROOT / "logs"
    log_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    failures: list[tuple[str, str]] = []
    for study in names:
        study_dir = result_root / study
        study_dir.mkdir(parents=True, exist_ok=True)
        for name, config, checkpoint in studies[study]:
            if only is not None and name not in only:
                continue
            result_path = study_dir / f"{name}.json"
            if result_path.exists() and not args.force:
                print(f"[skip] {study}/{name} (exists)")
                continue
            cmd = build_command(config, result_path, checkpoint)
            if args.dry_run:
                print(" ".join(cmd))
                continue
            log_path = log_root / f"{study}_{name}.log"
            print(f"[start] {study}/{name}", flush=True)
            start = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log_file:
                proc = subprocess.run(
                    cmd,
                    cwd=str(ROOT),
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            elapsed = time.perf_counter() - start
            if proc.returncode == 0:
                print(f"[done] {study}/{name} ({elapsed:.1f}s)", flush=True)
            else:
                print(
                    f"[fail] {study}/{name} rc={proc.returncode} "
                    f"(see {log_path})",
                    flush=True,
                )
                failures.append((study, name))
    if failures:
        print("Failures:", failures)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
