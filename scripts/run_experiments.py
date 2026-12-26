#!/usr/bin/env python3
"""Run reproducible validation experiments by launching train.py workers.

The official test set is only evaluated for runs with evaluate_test=True
(the final selected model). All other runs only use train/validation data.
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
    "activation": "relu",
    "dropout": 0.0,
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "l1_weight_decay": 0.0,
    "loss": "cross_entropy",
    "normalization": "standard",
    "early_stop_patience": 0,
    "epochs": 40,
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


def define_studies() -> dict[str, list[tuple[str, dict[str, Any], bool]]]:
    """Return study -> list of (run_name, config, evaluate_test)."""
    studies: dict[str, list[tuple[str, dict[str, Any], bool]]] = {}

    # 1. Classifier/architecture comparison with Adam (validation only, 20 epochs).
    studies["architecture"] = [
        ("linear", make_config(hidden_sizes=[], epochs=20), False),
        ("mlp_256", make_config(hidden_sizes=[256], epochs=20), False),
        ("mlp_512", make_config(hidden_sizes=[512], epochs=20), False),
        ("mlp_512_256", make_config(hidden_sizes=[512, 256], epochs=20), False),
        ("mlp_1024_512", make_config(hidden_sizes=[1024, 512], epochs=20), False),
    ]

    # 2. Activation comparison on MLP 256 (ReLU result is shared with architecture).
    studies["activation"] = [
        ("tanh", make_config(hidden_sizes=[256], activation="tanh", epochs=20), False),
        ("sigmoid", make_config(hidden_sizes=[256], activation="sigmoid", epochs=20), False),
    ]

    # 3. Optimizer learning-rate pilot on MLP 256 (10 epochs each).
    pilot: list[tuple[str, dict[str, Any], bool]] = []
    for lr in (0.02, 0.05, 0.1):
        pilot.append(
            (f"sgd_lr{lr}", make_config(hidden_sizes=[256], optimizer="sgd", lr=lr, epochs=10), False)
        )
    for opt in ("momentum", "nesterov"):
        for lr in (0.02, 0.05, 0.1):
            pilot.append(
                (
                    f"{opt}_lr{lr}",
                    make_config(hidden_sizes=[256], optimizer=opt, lr=lr, epochs=10),
                    False,
                )
            )
    for lr in (1e-4, 1e-3):
        pilot.append(
            (
                f"rmsprop_lr{lr}",
                make_config(hidden_sizes=[256], optimizer="rmsprop", lr=lr, epochs=10),
                False,
            )
        )
    for lr in (3e-4, 1e-3):
        pilot.append(
            (
                f"adam_lr{lr}",
                make_config(hidden_sizes=[256], optimizer="adam", lr=lr, epochs=10),
                False,
            )
        )
    for lr in (0.003, 0.01, 0.03):
        pilot.append(
            (
                f"adagrad_lr{lr}",
                make_config(hidden_sizes=[256], optimizer="adagrad", lr=lr, epochs=10),
                False,
            )
        )
    for lr in (1e-3, 3e-3):
        pilot.append(
            (
                f"adamax_lr{lr}",
                make_config(hidden_sizes=[256], optimizer="adamax", lr=lr, epochs=10),
                False,
            )
        )
    studies["optimizer_pilot"] = pilot

    # 4. Optimizer comparison with selected learning rates (20 epochs).
    # Selected by validation accuracy in the 10-epoch pilot above.
    selected_lrs = {
        "sgd": 0.02,
        "momentum": 0.02,
        "nesterov": 0.02,
        "rmsprop": 1e-4,
        "adam": 3e-4,
        "adagrad": 0.03,
        "adamax": 3e-3,
    }
    studies["optimizer_comparison"] = [
        (
            opt,
            make_config(hidden_sizes=[256], optimizer=opt, lr=lr, epochs=20),
            False,
        )
        for opt, lr in selected_lrs.items()
    ]

    # 5. Regularization study on MLP 512 (20 epochs).
    studies["regularization"] = [
        ("dropout_0.0", make_config(hidden_sizes=[512], dropout=0.0, epochs=20), False),
        ("dropout_0.3", make_config(hidden_sizes=[512], dropout=0.3, epochs=20), False),
        ("wd_0.0", make_config(hidden_sizes=[512], weight_decay=0.0, epochs=20), False),
        ("wd_1e-3", make_config(hidden_sizes=[512], weight_decay=1e-3, epochs=20), False),
        ("wd_1e-2", make_config(hidden_sizes=[512], weight_decay=1e-2, epochs=20), False),
        ("l1_1e-5", make_config(hidden_sizes=[512], l1_weight_decay=1e-5, epochs=20), False),
        ("l1_1e-4", make_config(hidden_sizes=[512], l1_weight_decay=1e-4, epochs=20), False),
        ("l1_1e-3", make_config(hidden_sizes=[512], l1_weight_decay=1e-3, epochs=20), False),
    ]

    # 6. Data augmentation / regularization / LR schedule study (validation only).
    # Baselines without augmentation are reused from architecture (MLP 512) and
    # regularization (dropout 0.3) by summarize_results.py.
    studies["augmentation"] = [
        (
            "flip_shift4_d0",
            make_config(
                hidden_sizes=[512],
                dropout=0.0,
                epochs=20,
                augment=True,
                hflip=True,
                max_shift=4,
            ),
            False,
        ),
        (
            "flip_shift4_d03",
            make_config(
                hidden_sizes=[512],
                dropout=0.3,
                epochs=20,
                augment=True,
                hflip=True,
                max_shift=4,
            ),
            False,
        ),
        (
            "flip_shift4_d03_wd1e-3",
            make_config(
                hidden_sizes=[512],
                dropout=0.3,
                weight_decay=1e-3,
                epochs=20,
                augment=True,
                hflip=True,
                max_shift=4,
            ),
            False,
        ),
        (
            "flip_shift4_d03_cosine",
            make_config(
                hidden_sizes=[512],
                dropout=0.3,
                epochs=20,
                augment=True,
                hflip=True,
                max_shift=4,
                lr_schedule="cosine",
            ),
            False,
        ),
    ]

    # 7. Follow-up cosine-schedule ablation around the best augmentation setup.
    studies["schedule"] = [
        (
            "no_augment_d0_cosine",
            make_config(
                hidden_sizes=[512],
                dropout=0.0,
                epochs=20,
                lr_schedule="cosine",
            ),
            False,
        ),
        (
            "flip_shift4_d0_cosine",
            make_config(
                hidden_sizes=[512],
                dropout=0.0,
                epochs=20,
                augment=True,
                hflip=True,
                max_shift=4,
                lr_schedule="cosine",
            ),
            False,
        ),
        (
            "flip_shift4_d02_cosine",
            make_config(
                hidden_sizes=[512],
                dropout=0.2,
                epochs=20,
                augment=True,
                hflip=True,
                max_shift=4,
                lr_schedule="cosine",
            ),
            False,
        ),
    ]

    # 8. Loss function comparison on MLP 256 (20 epochs, validation only).
    studies["loss"] = [
        ("cross_entropy", make_config(hidden_sizes=[256], loss="cross_entropy", epochs=20), False),
        ("mse", make_config(hidden_sizes=[256], loss="mse", epochs=20), False),
        ("hinge", make_config(hidden_sizes=[256], loss="hinge", epochs=20), False),
    ]

    # 9. Batch GD / mini-batch GD / online GD comparison on MLP 256.
    studies["batch_size"] = [
        (
            "full_batch",
            make_config(hidden_sizes=[256], batch_size=45000, epochs=40),
            False,
        ),
        (
            "mini_batch_512",
            make_config(hidden_sizes=[256], batch_size=512, epochs=20),
            False,
        ),
        (
            "mini_batch_128",
            make_config(hidden_sizes=[256], batch_size=128, epochs=20),
            False,
        ),
        (
            "mini_batch_32",
            make_config(hidden_sizes=[256], batch_size=32, epochs=20),
            False,
        ),
        (
            "online",
            make_config(hidden_sizes=[256], batch_size=1, epochs=1, lr=1e-4),
            False,
        ),
    ]

    # 10. Input normalization ablation on MLP 256 (20 epochs).
    studies["normalization"] = [
        (
            "standard",
            make_config(hidden_sizes=[256], normalization="standard", epochs=20),
            False,
        ),
        (
            "unit",
            make_config(hidden_sizes=[256], normalization="unit", epochs=20),
            False,
        ),
        (
            "none",
            make_config(hidden_sizes=[256], normalization="none", epochs=20),
            False,
        ),
    ]

    # 11. Early stopping ablation on MLP 256 (max 40 epochs).
    studies["early_stopping"] = [
        (
            "fixed_40",
            make_config(hidden_sizes=[256], epochs=40, early_stop_patience=0),
            False,
        ),
        (
            "early_stop_p5",
            make_config(hidden_sizes=[256], epochs=40, early_stop_patience=5),
            False,
        ),
    ]

    return studies

def hidden_to_cli(hidden: list[int]) -> str:
    return ",".join(str(h) for h in hidden) if hidden else "none"


def build_command(
    config: dict[str, Any],
    result_path: Path,
    checkpoint_path: Path | None = None,
    evaluate_test: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--hidden",
        hidden_to_cli(config["hidden_sizes"]),
        "--activation",
        str(config["activation"]),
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
        str(config.get("l1_weight_decay", 0.0)),
        "--loss",
        str(config.get("loss", "cross_entropy")),
        "--normalization",
        str(config.get("normalization", "standard")),
        "--early-stop-patience",
        str(config.get("early_stop_patience", 0)),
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
    if checkpoint_path is not None:
        cmd.extend(["--save-checkpoint", str(checkpoint_path)])
    if evaluate_test:
        cmd.append("--evaluate-test")
    return cmd


def run_study(
    study: str,
    runs: list[tuple[str, dict[str, Any], bool]],
    *,
    jobs: int,
    threads: int,
    force: bool,
    result_root: Path,
    checkpoint_root: Path,
    log_root: Path,
    only: list[str] | None = None,
) -> None:
    study_dir = result_root / study
    study_dir.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    checkpoint_root.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[str, dict[str, Any], bool, Path, Path | None, Path]] = []
    for name, config, evaluate_test in runs:
        if only and name not in only:
            continue
        result_path = study_dir / f"{name}.json"
        if result_path.exists() and not force:
            print(f"[skip] {study}/{name} (exists)")
            continue
        checkpoint_path = None
        if evaluate_test:
            checkpoint_path = checkpoint_root / f"{study}_{name}.npz"
        log_path = log_root / f"{study}_{name}.log"
        pending.append((name, config, evaluate_test, result_path, checkpoint_path, log_path))

    if not pending:
        print(f"[{study}] nothing to run")
        return

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["NUMEXPR_NUM_THREADS"] = str(threads)

    active: list[tuple[str, subprocess.Popen[str], Any, float]] = []
    failures: list[tuple[str, int, str]] = []
    start_all = time.perf_counter()

    def launch(item: tuple[str, dict[str, Any], bool, Path, Path | None, Path]) -> None:
        name, config, evaluate_test, result_path, checkpoint_path, log_path = item
        cmd = build_command(config, result_path, checkpoint_path, evaluate_test)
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
        print(f"[start] {study}/{name} ({len(active)} active)")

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
                print(f"[FAIL] {study}/{name} rc={return_code} ({elapsed:.1f}s)")
                failures.append((name, return_code, str(log_root / f"{study}_{name}.log")))
        active = still_active
        if active and (next_idx < len(pending) or active):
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
    parser.add_argument("--checkpoint-root", default=str(ROOT / "checkpoints"))
    parser.add_argument("--log-root", default=str(ROOT / "results" / "logs"))
    args = parser.parse_args()

    studies = define_studies()
    if args.list:
        for name, runs in studies.items():
            print(f"{name}: {', '.join(run for run, _, _ in runs)}")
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
            checkpoint_root=Path(args.checkpoint_root),
            log_root=Path(args.log_root),
            only=args.only,
        )


if __name__ == "__main__":
    main()
