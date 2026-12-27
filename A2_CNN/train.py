#!/usr/bin/env python3
"""Train a CNN on CIFAR-10 with validation-based model selection.

Examples:
    python train.py --arch resnet18_w32 --augment basic --epochs 15
    python train.py --arch resnet18_w32 --optimizer sgd --lr 0.1 \
        --augment basic --mixup-alpha 0.2 --label-smoothing 0.1 \
        --lr-schedule cosine --warmup-epochs 2 --epochs 35 --evaluate-test \
        --save-checkpoint checkpoints/final.pt --save-result results/final.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import CLASS_NAMES
from src.trainer import DEFAULT_CONFIG, train_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=DEFAULT_CONFIG["data_dir"])
    parser.add_argument("--val-size", type=int, default=DEFAULT_CONFIG["val_size"])
    parser.add_argument("--split-seed", type=int, default=DEFAULT_CONFIG["split_seed"])

    model = parser.add_argument_group("model")
    model.add_argument(
        "--arch",
        choices=["resnet18", "resnet18_w32"],
        default=DEFAULT_CONFIG["arch"],
    )
    model.add_argument("--kernel-size", type=int, default=DEFAULT_CONFIG["kernel_size"])
    model.add_argument(
        "--norm",
        choices=["batch", "group", "layer", "none"],
        default=DEFAULT_CONFIG["norm"],
    )
    model.add_argument("--dropout", type=float, default=DEFAULT_CONFIG["dropout"])

    optim = parser.add_argument_group("optimization")
    optim.add_argument(
        "--optimizer",
        choices=["sgd", "adam", "adamw"],
        default=DEFAULT_CONFIG["optimizer"],
    )
    optim.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    optim.add_argument("--momentum", type=float, default=DEFAULT_CONFIG["momentum"])
    optim.add_argument(
        "--no-nesterov",
        dest="nesterov",
        action="store_false",
        help="disable Nesterov momentum for SGD",
    )
    optim.add_argument(
        "--weight-decay", type=float, default=DEFAULT_CONFIG["weight_decay"]
    )
    optim.add_argument(
        "--label-smoothing", type=float, default=DEFAULT_CONFIG["label_smoothing"]
    )
    optim.add_argument(
        "--mixup-alpha", type=float, default=DEFAULT_CONFIG["mixup_alpha"]
    )
    optim.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    optim.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    optim.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    optim.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine"],
        default=DEFAULT_CONFIG["lr_schedule"],
    )
    optim.add_argument("--lr-min", type=float, default=DEFAULT_CONFIG["lr_min"])
    optim.add_argument(
        "--warmup-epochs", type=int, default=DEFAULT_CONFIG["warmup_epochs"]
    )

    data = parser.add_argument_group("data")
    data.add_argument(
        "--augment",
        choices=["none", "basic", "cutout"],
        default=DEFAULT_CONFIG["augment"],
    )
    data.add_argument(
        "--cutout-size", type=int, default=DEFAULT_CONFIG["cutout_size"]
    )
    data.add_argument(
        "--num-workers", type=int, default=DEFAULT_CONFIG["num_workers"]
    )

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--device", default=DEFAULT_CONFIG["device"])
    runtime.add_argument(
        "--evaluate-test",
        action="store_true",
        help="evaluate the official test set (only for the final model)",
    )
    runtime.add_argument("--save-checkpoint", default=None)
    runtime.add_argument("--save-result", default=None)
    runtime.add_argument("--log-every", type=int, default=5)
    runtime.add_argument("--quiet", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = {
        "data_dir": args.data_dir,
        "val_size": args.val_size,
        "split_seed": args.split_seed,
        "arch": args.arch,
        "kernel_size": args.kernel_size,
        "norm": args.norm,
        "dropout": args.dropout,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "momentum": args.momentum,
        "nesterov": args.nesterov,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "mixup_alpha": args.mixup_alpha,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "augment": args.augment,
        "cutout_size": args.cutout_size,
        "lr_schedule": args.lr_schedule,
        "lr_min": args.lr_min,
        "warmup_epochs": args.warmup_epochs,
        "num_workers": args.num_workers,
        "device": args.device,
    }
    _, result = train_model(
        config,
        evaluate_test=args.evaluate_test,
        checkpoint_path=args.save_checkpoint,
        result_path=args.save_result,
        verbose=not args.quiet,
        log_every=args.log_every,
    )
    if args.quiet:
        line = (
            f"{args.save_result or 'run'}: best_epoch={result['best_epoch']} "
            f"val_acc={result['best_val_accuracy']:.4f} "
            f"val_loss={result['best_val_loss']:.4f} "
            f"params={result['num_parameters']} "
            f"time={result['train_time_sec']:.1f}s"
        )
        if "test" in result:
            line += f" test_acc={result['test']['accuracy']:.4f}"
        print(line)

    if args.evaluate_test and not args.quiet:
        accs = result["test"]["per_class_accuracy"]
        print("Per-class test accuracy:")
        for name, acc in zip(CLASS_NAMES, accs):
            print(f"  {name:10s} {acc * 100:6.2f}%")


if __name__ == "__main__":
    main()
