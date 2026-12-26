#!/usr/bin/env python3
"""Train a NumPy MLP on CIFAR-10.

Examples:
    python train.py --hidden 512,256 --optimizer adam --lr 1e-3 --epochs 40
    python train.py --hidden 1024,512 --optimizer adam --lr 1e-3 \
        --dropout 0.2 --augment --lr-schedule cosine --epochs 80 \
        --evaluate-test --save-checkpoint checkpoints/final_model.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import get_data
from src.trainer import DEFAULT_CONFIG, train_model


def parse_hidden(value: str) -> list[int]:
    value = value.strip().lower()
    if value in {"", "none", "linear", "0"}:
        return []
    try:
        sizes = [int(part) for part in value.split(",") if part.strip() != ""]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "hidden sizes must be comma-separated integers, e.g. 512,256"
        ) from exc
    if any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("hidden sizes must be positive")
    return sizes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--hidden", type=parse_hidden, default=DEFAULT_CONFIG["hidden_sizes"])
    parser.add_argument(
        "--activation",
        choices=["relu", "tanh", "sigmoid"],
        default=DEFAULT_CONFIG["activation"],
    )
    parser.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])
    parser.add_argument(
        "--optimizer",
        choices=[
            "sgd",
            "momentum",
            "nesterov",
            "rmsprop",
            "adam",
            "adagrad",
            "adamax",
        ],
        default=DEFAULT_CONFIG["optimizer"],
    )
    parser.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    parser.add_argument("--momentum", type=float, default=DEFAULT_CONFIG["momentum"])
    parser.add_argument(
        "--weight-decay", type=float, default=DEFAULT_CONFIG["weight_decay"]
    )
    parser.add_argument(
        "--l1-weight-decay",
        type=float,
        default=DEFAULT_CONFIG["l1_weight_decay"],
        help="L1 regularization strength (Lp with p=1)",
    )
    parser.add_argument(
        "--loss",
        choices=["cross_entropy", "mse", "hinge"],
        default=DEFAULT_CONFIG["loss"],
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=DEFAULT_CONFIG["early_stop_patience"],
        help="stop if validation accuracy does not improve for N epochs (0 = off)",
    )
    parser.add_argument(
        "--normalization",
        choices=["standard", "unit", "none"],
        default=DEFAULT_CONFIG["normalization"],
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    parser.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    parser.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine"],
        default=DEFAULT_CONFIG["lr_schedule"],
    )
    parser.add_argument("--lr-min", type=float, default=DEFAULT_CONFIG["lr_min"])
    parser.add_argument("--augment", action="store_true", help="flip + shift augmentation")
    parser.add_argument("--no-hflip", action="store_true")
    parser.add_argument("--max-shift", type=int, default=DEFAULT_CONFIG["max_shift"])
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="evaluate the official test set (use only for the final model)",
    )
    parser.add_argument("--save-checkpoint", default=None)
    parser.add_argument("--save-result", default=None)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = {
        "hidden_sizes": args.hidden,
        "activation": args.activation,
        "dropout": args.dropout,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "l1_weight_decay": args.l1_weight_decay,
        "loss": args.loss,
        "normalization": args.normalization,
        "early_stop_patience": args.early_stop_patience,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "augment": args.augment,
        "hflip": not args.no_hflip,
        "max_shift": args.max_shift,
        "lr_schedule": args.lr_schedule,
        "lr_min": args.lr_min,
    }

    data = get_data(
        data_dir=args.data_dir,
        val_size=args.val_size,
        seed=args.split_seed,
        normalization=args.normalization,
    )
    _, result = train_model(
        config,
        data,
        evaluate_test=args.evaluate_test,
        checkpoint_path=args.save_checkpoint,
        result_path=args.save_result,
        verbose=not args.quiet,
        log_every=args.log_every,
    )

    if args.quiet:
        print(
            f"{args.save_result or 'run'}: "
            f"best_epoch={result['best_epoch']} "
            f"val_acc={result['best_val_accuracy']:.4f} "
            f"val_loss={result['best_val_loss']:.4f} "
            f"time={result['train_time_sec']:.1f}s"
        )


if __name__ == "__main__":
    main()
