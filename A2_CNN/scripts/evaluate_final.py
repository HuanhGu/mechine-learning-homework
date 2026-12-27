#!/usr/bin/env python3
"""Evaluate one model or an ensemble on validation (and optionally test) data.

Examples:
    # validation only (used while selecting the final model)
    python scripts/evaluate_final.py --checkpoints checkpoints/final_seed0.pt \
        --tta --output results/final/single_val.json

    # final test evaluation + figures (test set used only here)
    python scripts/evaluate_final.py --checkpoints \
        checkpoints/final_seed0.pt checkpoints/final_seed1.pt \
        checkpoints/final_seed2.pt --tta --evaluate-test \
        --output results/final/final_eval.json
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import (
    CLASS_NAMES,
    ImageDataset,
    load_cifar10,
    prepare_images,
    stratified_split,
)
from src.metrics import (
    detailed_metrics,
    detailed_metrics_from_probs,
    fit_temperature,
    softmax_np,
)
from src.models import build_model, count_parameters
from src.plots import (
    save_calibration,
    save_confusion_matrix,
    save_misclassified,
    save_per_class_accuracy,
)
from src.utils import save_json


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta: bool = False,
) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        if tta:
            logits = 0.5 * (logits + model(torch.flip(images, dims=[3])))
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def make_eval_loader(
    images: torch.Tensor,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int = 256,
    num_workers: int = 4,
) -> DataLoader:
    dataset = ImageDataset(images, labels, indices, augment="none")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--val-size", type=int, default=5000)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--tta", action="store_true", help="horizontal-flip TTA")
    parser.add_argument(
        "--average",
        choices=["probs", "logits"],
        default="probs",
        help="ensemble averaging method",
    )
    parser.add_argument("--output", default=str(ROOT / "results/final/final_eval.json"))
    parser.add_argument(
        "--figure-dir", default=str(ROOT / "results/figures")
    )
    parser.add_argument("--misclassified-count", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    raw = load_cifar10(args.data_dir)
    train_idx, val_idx = stratified_split(
        raw["y_train"], val_size=args.val_size, seed=args.split_seed
    )
    y_val = raw["y_train"][val_idx]
    y_test = raw["y_test"]
    val_indices = np.arange(len(val_idx), dtype=np.int64)
    test_indices = np.arange(len(y_test), dtype=np.int64)

    norm_cache: dict[tuple[Any, Any], tuple[torch.Tensor, torch.Tensor | None]] = {}
    individual: list[dict[str, Any]] = []
    val_logits_list: list[np.ndarray] = []
    test_logits_list: list[np.ndarray] = []

    for checkpoint_path in args.checkpoints:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        config = checkpoint["config"]
        model = build_model(config)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        mean = np.asarray(checkpoint["mean"], dtype=np.float32)
        std = np.asarray(checkpoint["std"], dtype=np.float32)

        key = (tuple(np.round(mean, 6)), tuple(np.round(std, 6)))
        if key not in norm_cache:
            x_val = prepare_images(raw["x_train"][val_idx], mean, std)
            x_test = (
                prepare_images(raw["x_test"], mean, std)
                if args.evaluate_test
                else None
            )
            norm_cache[key] = (x_val, x_test)
        x_val, x_test = norm_cache[key]

        val_loader = make_eval_loader(
            x_val, y_val, val_indices, args.batch_size, args.num_workers
        )
        val_logits = predict_logits(model, val_loader, device, args.tta)
        val_logits_list.append(val_logits)
        val_metrics = detailed_metrics(val_logits, y_val)

        test_metrics = None
        if args.evaluate_test and x_test is not None:
            test_loader = make_eval_loader(
                x_test, y_test, test_indices, args.batch_size, args.num_workers
            )
            test_logits = predict_logits(model, test_loader, device, args.tta)
            test_logits_list.append(test_logits)
            test_metrics = detailed_metrics(test_logits, y_test)

        record: dict[str, Any] = {
            "checkpoint": str(checkpoint_path),
            "arch": config.get("arch"),
            "num_parameters": int(
                checkpoint.get("num_parameters", count_parameters(model))
            ),
            "config": config,
            "val": val_metrics,
        }
        if test_metrics is not None:
            record["test"] = test_metrics
        individual.append(record)
        print(
            f"[model] {Path(checkpoint_path).name} "
            f"val_acc={val_metrics['accuracy']:.4f}"
            + (
                f" test_acc={test_metrics['accuracy']:.4f}"
                if test_metrics is not None
                else ""
            ),
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Ensemble probabilities / logits.
    val_probs_models = [softmax_np(logits) for logits in val_logits_list]
    if args.average == "probs":
        val_ens_probs = np.mean(val_probs_models, axis=0)
    else:
        val_ens_probs = softmax_np(np.mean(val_logits_list, axis=0))
    val_ens_log_probs = np.log(np.clip(val_ens_probs, 1e-12, None))
    val_ens = detailed_metrics_from_probs(val_ens_probs, y_val)

    test_ens = None
    test_ens_probs = None
    test_ens_log_probs = None
    if args.evaluate_test and test_logits_list:
        test_probs_models = [softmax_np(logits) for logits in test_logits_list]
        if args.average == "probs":
            test_ens_probs = np.mean(test_probs_models, axis=0)
        else:
            test_ens_probs = softmax_np(np.mean(test_logits_list, axis=0))
        test_ens_log_probs = np.log(np.clip(test_ens_probs, 1e-12, None))
        test_ens = detailed_metrics_from_probs(test_ens_probs, y_test)

    # Post-hoc temperature scaling fitted on validation data only.
    temperature = fit_temperature(val_ens_log_probs, y_val)
    scaled_val_probs = softmax_np(val_ens_log_probs / temperature)
    scaled_val = detailed_metrics_from_probs(scaled_val_probs, y_val)
    scaled_test = None
    scaled_test_probs = None
    if test_ens_probs is not None and test_ens_log_probs is not None:
        scaled_test_probs = softmax_np(test_ens_log_probs / temperature)
        scaled_test = detailed_metrics_from_probs(scaled_test_probs, y_test)

    summary: dict[str, Any] = {
        "checkpoints": [str(path) for path in args.checkpoints],
        "ensemble_method": args.average,
        "tta": args.tta,
        "evaluate_test": args.evaluate_test,
        "individual": individual,
        "ensemble": {"val": val_ens},
        "temperature": {"fitted_on": "val", "value": temperature, "val": scaled_val},
    }
    if test_ens is not None:
        summary["ensemble"]["test"] = test_ens
        summary["temperature"]["test"] = scaled_test

    output_path = Path(args.output)
    save_json(output_path, summary)

    print(
        f"[ensemble/{args.average}{', TTA' if args.tta else ''}] "
        f"val_acc={val_ens['accuracy']:.4f} val_loss={val_ens['loss']:.4f} "
        f"val_ece={val_ens['ece']:.4f}"
    )
    if test_ens is not None:
        print(
            f"[ensemble test] acc={test_ens['accuracy']:.4f} "
            f"loss={test_ens['loss']:.4f} ece={test_ens['ece']:.4f}"
        )
        print(
            f"[temperature T={temperature:.4f}] val_ece={scaled_val['ece']:.4f} "
            f"test_ece={scaled_test['ece']:.4f} "
            f"test_nll {test_ens['nll']:.4f} -> {scaled_test['nll']:.4f}"
        )

        figure_dir = Path(args.figure_dir)
        save_confusion_matrix(
            np.asarray(test_ens["confusion_matrix"]),
            CLASS_NAMES,
            figure_dir / "final_confusion_matrix.png",
            title="Final model - test confusion matrix",
        )
        save_per_class_accuracy(
            test_ens["per_class_accuracy"],
            CLASS_NAMES,
            figure_dir / "final_per_class_accuracy.png",
            title="Final model - test accuracy per class",
        )
        save_calibration(
            test_ens_probs,
            y_test,
            scaled_test_probs,
            figure_dir / "final_calibration.png",
            title=f"Final model - test calibration (T={temperature:.3f})",
        )

        predictions = test_ens_probs.argmax(axis=1)
        confidence = test_ens_probs.max(axis=1)
        wrong = np.flatnonzero(predictions != y_test)
        order = wrong[np.argsort(-confidence[wrong])]
        chosen = order[: args.misclassified_count]
        save_misclassified(
            raw["x_test"][chosen],
            y_test[chosen],
            predictions[chosen],
            confidence[chosen],
            CLASS_NAMES,
            figure_dir / "final_misclassified.png",
            title="Final model - most confident test errors",
        )
        print(f"[saved] {output_path} and figures under {figure_dir}")

    if test_ens is not None:
        print("Per-class test accuracy:")
        for name, acc in zip(CLASS_NAMES, test_ens["per_class_accuracy"]):
            print(f"  {name:10s} {acc * 100:6.2f}%")


if __name__ == "__main__":
    main()
