#!/usr/bin/env python3
"""Cross-validation and hyperparameter search on validation data only.

Studies:
  hpo  - controlled search over 8 SimpleCNN configurations on the
         fixed 45k/5k train/validation split.
  cv   - 5-fold stratified cross-validation of the baseline and the best HPO
         configuration over the 50k training images (test set untouched).
  all  - hpo then cv.
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_cifar10, stratified_kfold_indices
from src.trainer import train_model
from src.utils import load_json, save_json

HPO_EPOCHS = 15
CV_EPOCHS = 15

BASE = {
    "arch": "simplecnn",
    "kernel_size": 3,
    "channels": [32, 64, 128],
    "blocks_per_stage": 2,
    "norm": "batch",
    "dropout": 0.2,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "nesterov": True,
    "weight_decay": 1e-4,
    "label_smoothing": 0.0,
    "mixup_alpha": 0.0,
    "epochs": HPO_EPOCHS,
    "batch_size": 128,
    "seed": 0,
    "augment": "basic",
    "cutout_size": 16,
    "lr_schedule": "cosine",
    "lr_min": 0.0,
    "warmup_epochs": 0,
    "early_stop_patience": 0,
    "grad_clip": 0.0,
    "num_workers": 4,
    "device": "auto",
}


def hpo_candidates() -> list[dict[str, Any]]:
    """8 controlled configurations covering optimizer/lr/dropout/wd/kernel."""
    trials = [
        {"name": "baseline", "config": dict(BASE)},
        {"config": {"optimizer": "adam", "lr": 1e-3, "dropout": 0.0, "weight_decay": 1e-4, "kernel_size": 3}},
        {"config": {"optimizer": "adamw", "lr": 1e-3, "dropout": 0.0, "weight_decay": 5e-4, "kernel_size": 3}},
        {"config": {"optimizer": "adamw", "lr": 1e-3, "dropout": 0.2, "weight_decay": 5e-4, "kernel_size": 3}},
        {"config": {"optimizer": "adamw", "lr": 1e-3, "dropout": 0.0, "weight_decay": 5e-4, "kernel_size": 5}},
        {"config": {"optimizer": "adamw", "lr": 1e-3, "dropout": 0.2, "weight_decay": 1e-3, "kernel_size": 5}},
        {"config": {"optimizer": "sgd", "lr": 0.05, "dropout": 0.2, "weight_decay": 5e-4, "kernel_size": 3}},
        {"config": {"optimizer": "sgd", "lr": 0.1, "dropout": 0.0, "weight_decay": 5e-4, "kernel_size": 3}},
    ]
    candidates = []
    for index, trial in enumerate(trials):
        name = trial.get("name", f"trial_{index:02d}")
        cfg = dict(BASE)
        cfg.update(trial["config"])
        candidates.append({"name": name, "config": cfg})
    return candidates


def run_hpo(raw: dict[str, np.ndarray], force: bool) -> dict[str, Any]:
    hpo_dir = ROOT / "results" / "hpo"
    runs_dir = hpo_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = hpo_dir / "hpo_summary.json"
    candidates = hpo_candidates()
    runs_info: list[dict[str, Any]] = []
    for candidate in candidates:
        name = candidate["name"]
        config = candidate["config"]
        result_path = runs_dir / f"{name}.json"
        if result_path.exists() and not force:
            result = load_json(result_path)
            print(f"[skip] hpo/{name} val_acc={result['best_val_accuracy']:.4f}")
        else:
            start = time.perf_counter()
            _, result = train_model(
                config,
                raw=raw,
                evaluate_test=False,
                result_path=result_path,
                verbose=False,
            )
            print(
                f"[done] hpo/{name} val_acc={result['best_val_accuracy']:.4f} "
                f"val_loss={result['best_val_loss']:.4f} "
                f"({time.perf_counter() - start:.1f}s)",
                flush=True,
            )
        runs_info.append(
            {
                "name": name,
                "config": config,
                "result_path": str(result_path.relative_to(ROOT)),
                "best_epoch": result["best_epoch"],
                "val_accuracy": result["best_val_accuracy"],
                "val_loss": result["best_val_loss"],
                "num_parameters": result["num_parameters"],
            }
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Highest validation accuracy; tie-break by lower validation loss.
    best = max(
        runs_info,
        key=lambda item: (item["val_accuracy"], -item["val_loss"]),
    )
    summary = {
        "epochs": HPO_EPOCHS,
        "split": {"val_size": 5000, "split_seed": 42},
        "space": {
            "optimizer_lr_pairs": [
                ["adam", 1e-3],
                ["adamw", 1e-3],
                ["sgd", 0.05],
                ["sgd", 0.1],
            ],
            "dropout": [0.0, 0.2],
            "weight_decay": [1e-4, 5e-4, 1e-3],
            "kernel_size": [3, 5],
            "selection": "validation accuracy (tie: lower validation loss)",
        },
        "runs": runs_info,
        "best_run": best["name"],
        "best_config": best["config"],
        "best_val_accuracy": best["val_accuracy"],
        "best_val_loss": best["val_loss"],
    }
    save_json(summary_path, summary)
    print(
        f"[hpo best] {best['name']} val_acc={best['val_accuracy']:.4f} "
        f"config={best['config']}"
    )
    return summary


def run_cv(raw: dict[str, np.ndarray], force: bool) -> None:
    summary_path = ROOT / "results" / "hpo" / "hpo_summary.json"
    if not summary_path.exists():
        raise SystemExit("Run --study hpo first (results/hpo/hpo_summary.json missing)")
    hpo_summary = load_json(summary_path)
    best_config = dict(hpo_summary["best_config"])
    best_config["epochs"] = CV_EPOCHS

    cv_dir = ROOT / "results" / "cv"
    cv_dir.mkdir(parents=True, exist_ok=True)
    folds = stratified_kfold_indices(raw["y_train"], n_splits=5, seed=42)

    configs = {
        "baseline": {**BASE, "epochs": CV_EPOCHS},
        "hpo_best": best_config,
    }
    for name, config in configs.items():
        aggregate_path = cv_dir / f"{name}.json"
        if aggregate_path.exists() and not force:
            print(f"[skip] cv/{name} (exists)")
            continue
        fold_records = []
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            fold_path = cv_dir / f"{name}_fold{fold_idx}.json"
            if fold_path.exists() and not force:
                result = load_json(fold_path)
            else:
                start = time.perf_counter()
                _, result = train_model(
                    config,
                    raw=raw,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    evaluate_test=False,
                    result_path=fold_path,
                    verbose=False,
                )
                print(
                    f"[cv] {name} fold {fold_idx + 1}/5 "
                    f"val_acc={result['best_val_accuracy']:.4f} "
                    f"({time.perf_counter() - start:.1f}s)",
                    flush=True,
                )
            fold_records.append(
                {
                    "fold": fold_idx,
                    "train_size": len(train_idx),
                    "val_size": len(val_idx),
                    "best_epoch": result["best_epoch"],
                    "val_accuracy": result["best_val_accuracy"],
                    "val_loss": result["best_val_loss"],
                }
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        accs = np.array([item["val_accuracy"] for item in fold_records])
        losses = np.array([item["val_loss"] for item in fold_records])
        aggregate = {
            "name": name,
            "config": config,
            "n_splits": 5,
            "folds": fold_records,
            "mean_accuracy": float(accs.mean()),
            "std_accuracy": float(accs.std(ddof=1)),
            "mean_loss": float(losses.mean()),
            "std_loss": float(losses.std(ddof=1)),
            "min_accuracy": float(accs.min()),
            "max_accuracy": float(accs.max()),
        }
        save_json(aggregate_path, aggregate)
        print(
            f"[cv {name}] {aggregate['mean_accuracy']:.4f} "
            f"± {aggregate['std_accuracy']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["hpo", "cv", "all"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    raw = load_cifar10(ROOT / "data")
    if args.study in {"hpo", "all"}:
        run_hpo(raw, force=args.force)
    if args.study in {"cv", "all"}:
        run_cv(raw, force=args.force)


if __name__ == "__main__":
    main()
