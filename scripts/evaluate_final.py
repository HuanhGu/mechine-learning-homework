#!/usr/bin/env python3
"""Load a saved checkpoint and evaluate it on the CIFAR-10 test set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import get_data
from src.model import MLP
from src.utils import load_checkpoint, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/final_model.npz")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--output", default=None, help="optional JSON output path")
    args = parser.parse_args()

    state, config = load_checkpoint(args.checkpoint)
    model = MLP(
        in_features=3072,
        hidden_sizes=config["hidden_sizes"],
        num_classes=10,
        activation=config["activation"],
        dropout=config.get("dropout", 0.0),
        seed=config["seed"],
        weight_decay=config["weight_decay"],
        loss=config.get("loss", "cross_entropy"),
        l1_weight_decay=config.get("l1_weight_decay", 0.0),
    )
    model.load_state_dict(state)

    data = get_data(args.data_dir, val_size=args.val_size, seed=args.split_seed)
    test_metrics = model.evaluate(data["x_test"], data["y_test"])
    val_metrics = model.evaluate(data["x_val"], data["y_val"])

    logits = model.predict_logits(data["x_test"])
    predictions = logits.argmax(axis=1)
    labels = data["y_test"]
    per_class = {
        data["class_names"][c]: float(
            (predictions[labels == c] == labels[labels == c]).mean()
        )
        for c in range(10)
    }

    output = {
        "checkpoint": str(args.checkpoint),
        "config": config,
        "val_accuracy": float(val_metrics["accuracy"]),
        "val_loss": float(val_metrics["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_loss": float(test_metrics["loss"]),
        "per_class_accuracy": per_class,
    }
    print(
        f"val_acc={output['val_accuracy']:.4f} val_loss={output['val_loss']:.4f} "
        f"test_acc={output['test_accuracy']:.4f} test_loss={output['test_loss']:.4f}"
    )
    print("per-class test accuracy:")
    for name, value in per_class.items():
        print(f"  {name:>10}: {value:.4f}")
    if args.output:
        save_json(args.output, output)


if __name__ == "__main__":
    main()
