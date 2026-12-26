#!/usr/bin/env python3
"""Run validation-only experiments by launching train.py workers.

The official test set is only evaluated by the final training command
(train.py --evaluate-test), never by these experiments.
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
    "hidden_sizes": [512],
    "dropout": 0.0,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "l1_weight_decay": 0.0,
    "loss": "cross_entropy",
    "normalization": "standard",
    "early_stop_patience": 0,
    "epochs": 20,
    "batch_size": 128,
    "seed": 0,
    "augment": False,
    "hflip": True,
    "max_shift": 4,
    "lr_schedule": "constant",
    "lr_min": 0.0,
}


def make_config(**overrides: Any) -> dict[str, Any]:
    config = dict(BASE_CONFIG)
    config.update(overrides)
    return config


def define_studies() -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """Return study name -> list of (run name, config)."""
    return {
        # Basic classifier: linear softmax vs. one-hidden-layer MLP.
        "architecture": [
            ("linear", make_config(hidden_sizes=[])),
            ("mlp_512", make_config(hidden_sizes=[512])),
        ],
        # Bonus 1: different loss functions (MLP 256).
        "loss": [
            ("cross_entropy", make_config(hidden_sizes=[256], loss="cross_entropy")),
            ("mse", make_config(hidden_sizes=[256], loss="mse")),
        ],
        # Bonus 2: different optimizers (learning rates chosen on validation).
        "optimizer_comparison": [
            ("sgd", make_config(hidden_sizes=[256], optimizer="sgd", lr=0.02)),
            ("momentum", make_config(hidden_sizes=[256], optimizer="momentum", lr=0.02)),
            ("adam", make_config(hidden_sizes=[256], optimizer="adam", lr=3e-4)),
        ],
        # Bonus 2: full-batch / mini-batch / online gradient descent.
        "batch_size": [
            ("full_batch", make_config(hidden_sizes=[256], batch_size=45000, epochs=40)),
            ("mini_batch_128", make_config(hidden_sizes=[256], batch_size=128)),
            ("online", make_config(hidden_sizes=[256], batch_size=1, epochs=1, lr=1e-4)),
        ],
        # Bonus 1 / 3: L2, L1, dropout regularization (MLP 512).
        "regularization": [
            ("dropout_0.0", make_config(hidden_sizes=[512], dropout=0.0)),
            ("dropout_0.3", make_config(hidden_sizes=[512], dropout=0.3)),
            ("wd_1e-3", make_config(hidden_sizes=[512], weight_decay=1e-3)),
            ("l1_1e-4", make_config(hidden_sizes=[512], l1_weight_decay=1e-4)),
        ],
        # Bonus 3: input normalization ablation.
        "normalization": [
            ("standard", make_config(hidden_sizes=[256], normalization="standard")),
            ("unit", make_config(hidden_sizes=[256], normalization="unit")),
            ("none", make_config(hidden_sizes=[256], normalization="none")),
        ],
        # Bonus 3: early stopping.
        "early_stopping": [
            ("fixed_40", make_config(hidden_sizes=[256], epochs=40)),
            (
                "early_stop_p5",
                make_config(hidden_sizes=[256], epochs=40, early_stop_patience=5),
            ),
        ],
        # Bonus 3: data augmentation and cosine learning-rate schedule.
        "augmentation": [
            ("baseline", make_config(hidden_sizes=[512])),
            ("cosine", make_config(hidden_sizes=[512], lr_schedule="cosine")),
            (
                "aug_cosine",
                make_config(
                    hidden_sizes=[512],
                    augment=True,
                    hflip=True,
                    max_shift=4,
                    lr_schedule="cosine",
                ),
            ),
        ],
    }


def hidden_to_cli(hidden: list[int]) -> str:
    return ",".join(str(h) for h in hidden) if hidden else "none"


def build_command(
    config: dict[str, Any],
    result_path: Path,
    evaluate_test: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--hidden",
        hidden_to_cli(config["hidden_sizes"]),
        "--dropout",
        str(config["dropout"]),
        "--optimizer",
        str(config["optimizer"]),
        "--lr",
        str(config["lr"]),
        "--momentum",
        str(config["momentum"]),
        "--weight-decay",
        str(config["weight_decay"]),
        "--l1-weight-decay",
        str(config["l1_weight_decay"]),
        "--loss",
        str(config["loss"]),
        "--normalization",
        str(config["normalization"]),
        "--early-stop-patience",
        str(config["early_stop_patience"]),
        "--epochs",
        str(config["epochs"]),
        "--batch-size",
        str(config["batch_size"]),
        "--seed",
        str(config["seed"]),
        "--lr-schedule",
        str(config["lr_schedule"]),
        "--lr-min",
        str(config["lr_min"]),
        "--max-shift",
        str(config["max_shift"]),
        "--save-result",
        str(result_path),
        "--quiet",
    ]
    if config["augment"]:
        cmd.append("--augment")
    if not config["hflip"]:
        cmd.append("--no-hflip")
    if evaluate_test:
        cmd.append("--evaluate-test")
    return cmd


def run_study(
    study: str,
    runs: list[tuple[str, dict[str, Any]]],
    *,
    jobs: int,
    threads: int,
    force: bool,
    result_root: Path,
    log_root: Path,
    only: list[str] | None = None,
) -> None:
    study_dir = result_root / study
    study_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    pending = []
    for name, config in runs:
        if only and name not in only:
            continue
        result_path = study_dir / f"{name}.json"
        if result_path.exists() and not force:
            print(f"[skip] {study}/{name} (exists)")
            continue
        log_path = log_root / f"{study}_{name}.log"
        pending.append((name, config, result_path, log_path))

    if not pending:
        print(f"[{study}] nothing to run")
        return

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["NUMEXPR_NUM_THREADS"] = str(threads)

    active: list[tuple[str, subprocess.Popen[str], Any, float]] = []
    failures: list[tuple[str, int, Path]] = []
    start_all = time.perf_counter()

    def launch(item: tuple[str, dict[str, Any], Path, Path]) -> None:
        name, config, result_path, log_path = item
        cmd = build_command(config, result_path)
        log_file = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        active.append((name, proc, log_file, time.perf_counter()))
        print(f"[start] {study}/{name}")

    next_idx = 0
    while next_idx < len(pending) or active:
        while next_idx < len(pending) and len(active) < jobs:
            launch(pending[next_idx])
            next_idx += 1
        still_active = []
        for name, proc, log_file, started in active:
            return_code = proc.poll()
            if return_code is None:
                still_active.append((name, proc, log_file, started))
                continue
            log_file.close()
            elapsed = time.perf_counter() - started
            if return_code == 0:
                print(f"[done] {study}/{name} ({elapsed:.1f}s)")
            else:
                print(f"[FAIL] {study}/{name} rc={return_code}")
                failures.append((name, return_code, log_root / f"{study}_{name}.log"))
        active = still_active
        if active:
            time.sleep(0.5)

    print(f"[{study}] finished in {time.perf_counter() - start_all:.1f}s")
    if failures:
        for name, rc, log_path in failures:
            print(f"Failed {study}/{name} (rc={rc}); see {log_path}")
        raise SystemExit(1)


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", default="all", help="study name or 'all'")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="rerun existing results")
    parser.add_argument("--only", nargs="*", help="only run these run names")
    parser.add_argument("--list", action="store_true", help="list studies and exit")
    parser.add_argument("--result-root", default=str(ROOT / "results" / "studies"))
    parser.add_argument("--log-root", default=str(ROOT / "results" / "logs"))
    args = parser.parse_args()

    studies = define_studies()
    if args.list:
        for name, runs in studies.items():
            print(f"{name}: {', '.join(run for run, _ in runs)}")
        return
    if args.study == "all":
        selected = list(studies)
    elif args.study in studies:
        selected = [args.study]
    else:
        parser.error(f"unknown study '{args.study}', choose from {', '.join(studies)} or all")

    for study in selected:
        run_study(
            study,
            studies[study],
            jobs=args.jobs,
            threads=args.threads,
            force=args.force,
            result_root=Path(args.result_root),
            log_root=Path(args.log_root),
            only=args.only,
        )


if __name__ == "__main__":
    main()
