#!/usr/bin/env python3
"""Aggregate experiment JSON files into CSV tables and figures."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES  # noqa: E402
from src.plots import save_bar_chart, save_training_curves  # noqa: E402

STUDIES = ["architecture", "normalization", "dropout", "kernel_size", "augmentation"]
BASE_ORDER = ["architecture", "normalization", "dropout", "kernel_size", "augmentation"]
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
STUDY_DIR = ROOT / "results" / "studies"


def load_study(study: str) -> list[tuple[str, dict[str, Any]]]:
    study_dir = STUDY_DIR / study
    if not study_dir.exists():
        return []
    loaded = []
    for path in sorted(study_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            loaded.append((path.stem, json.load(f)))
    return loaded


def write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def config_bits(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "arch": config.get("arch"),
        "kernel_size": config.get("kernel_size"),
        "norm": config.get("norm"),
        "dropout": config.get("dropout"),
        "optimizer": config.get("optimizer"),
        "lr": config.get("lr"),
        "weight_decay": config.get("weight_decay"),
        "label_smoothing": config.get("label_smoothing"),
        "mixup_alpha": config.get("mixup_alpha"),
        "augment": config.get("augment"),
        "lr_schedule": config.get("lr_schedule"),
        "epochs": config.get("epochs"),
    }


def study_rows(study: str) -> list[dict[str, Any]]:
    rows = []
    for name, result in load_study(study):
        history = result.get("history", [])
        final_train_acc = history[-1]["train_accuracy"] if history else float("nan")
        final_val_acc = history[-1]["val_accuracy"] if history else float("nan")
        row = {
            "run": name,
            **config_bits(result["config"]),
            "num_parameters": result["num_parameters"],
            "best_epoch": result["best_epoch"],
            "epochs_run": result["epochs_run"],
            "best_val_accuracy": result["best_val_accuracy"],
            "best_val_loss": result["best_val_loss"],
            "final_train_accuracy": final_train_acc,
            "train_val_gap": final_train_acc - final_val_acc,
            "train_time_sec": result.get("train_time_sec"),
        }
        rows.append(row)
    return rows


def summarize_studies() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    for study in STUDIES:
        pairs = load_study(study)
        if not pairs:
            print(f"[skip] no results for {study}")
            continue
        rows = study_rows(study)
        columns = [
            "run", "arch", "kernel_size", "norm", "dropout", "optimizer", "lr",
            "weight_decay", "label_smoothing", "mixup_alpha", "augment",
            "lr_schedule", "epochs", "num_parameters", "best_epoch",
            "epochs_run", "best_val_accuracy", "best_val_loss",
            "final_train_accuracy", "train_val_gap", "train_time_sec",
        ]
        write_csv(TABLE_DIR / f"{study}.csv", columns, rows)
        print(f"\n== {study} ==")
        for row in rows:
            print(
                f"{row['run']:16s} val_acc={row['best_val_accuracy']:.4f} "
                f"val_loss={row['best_val_loss']:.4f} "
                f"params={row['num_parameters']} best_ep={row['best_epoch']} "
                f"gap={row['train_val_gap']:+.4f} time={row['train_time_sec']:.1f}s"
            )

        histories = {name: result["history"] for name, result in pairs}
        save_training_curves(
            histories,
            FIGURE_DIR / f"training_curves_{study}.png",
            title=f"{study.replace('_', ' ').title()} - validation accuracy",
            metric="val_accuracy",
        )
        if study == "dropout":
            save_training_curves(
                histories,
                FIGURE_DIR / "training_curves_dropout_train.png",
                title="Dropout - training accuracy (no augmentation)",
                metric="train_accuracy",
            )

    # Comparison bar charts.
    for study in ("architecture", "normalization", "dropout", "kernel_size", "augmentation"):
        rows = study_rows(study)
        if not rows:
            continue
        if study == "architecture":
            labels = [
                f"{row['run']}\n{row['num_parameters'] / 1e6:.2f}M" for row in rows
            ]
            title = "Architecture / depth comparison"
        elif study == "kernel_size":
            labels = [str(row["run"]) for row in rows]
            title = "Kernel size comparison"
        else:
            labels = [str(row["run"]) for row in rows]
            title = f"{study.replace('_', ' ').title()} comparison"
        values = [row["best_val_accuracy"] for row in rows]
        best_idx = int(np.argmax(values))
        save_bar_chart(
            labels,
            values,
            FIGURE_DIR / f"{study}_comparison.png",
            title=title,
            ylabel="Best validation accuracy (%)",
            highlight_index=best_idx,
            value_format="{:.2f}",
        )
        if study == "dropout":
            gaps = [row["train_val_gap"] for row in rows]
            save_bar_chart(
                [row["run"] for row in rows],
                gaps,
                FIGURE_DIR / "dropout_gap.png",
                title="Dropout - train minus validation accuracy (final epoch)",
                ylabel="Generalization gap (percentage points)",
                percent=True,
                value_format="{:+.1f}",
            )
        if study == "kernel_size":
            save_kernel_panel(rows)


def save_kernel_panel(rows: list[dict[str, Any]]) -> None:
    labels = [str(row["run"]) for row in rows]
    accs = np.array([row["best_val_accuracy"] for row in rows]) * 100.0
    params = np.array([row["num_parameters"] for row in rows]) / 1e6
    times = np.array([row["train_time_sec"] or 0.0 for row in rows])
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7))
    for ax, values, title, ylabel, fmt in [
        (axes[0], accs, "Validation accuracy", "Accuracy (%)", "{:.2f}%"),
        (axes[1], params, "Parameters", "Millions", "{:.2f}M"),
        (axes[2], times, "Training time", "Seconds", "{:.1f}s"),
    ]:
        bars = ax.bar(labels, values, color="#4C72B0")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=2, fontsize=8)
    fig.suptitle("Kernel size: accuracy / parameters / training cost", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "kernel_size_analysis.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def summarize_hpo() -> None:
    summary_path = ROOT / "results" / "hpo" / "hpo_summary.json"
    if not summary_path.exists():
        print("[skip] no HPO summary")
        return
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    rows = []
    for run in summary["runs"]:
        cfg = run["config"]
        rows.append(
            {
                "run": run["name"],
                **config_bits(cfg),
                "num_parameters": run["num_parameters"],
                "best_epoch": run["best_epoch"],
                "best_val_accuracy": run["val_accuracy"],
                "best_val_loss": run["val_loss"],
            }
        )
    columns = [
        "run", "optimizer", "lr", "dropout", "weight_decay", "kernel_size",
        "norm", "augment", "epochs", "num_parameters", "best_epoch",
        "best_val_accuracy", "best_val_loss",
    ]
    write_csv(TABLE_DIR / "hpo.csv", columns, rows)
    print("\n== HPO top 5 ==")
    for row in sorted(rows, key=lambda r: (-r["best_val_accuracy"], r["best_val_loss"]))[:5]:
        print(
            f"{row['run']:10s} acc={row['best_val_accuracy']:.4f} "
            f"loss={row['best_val_loss']:.4f} opt={row['optimizer']} "
            f"lr={row['lr']} drop={row['dropout']} wd={row['weight_decay']} "
            f"k={row['kernel_size']}"
        )
    names = [row["run"] for row in rows]
    accs = [row["best_val_accuracy"] for row in rows]
    best_idx = int(np.argmax(accs))
    save_bar_chart(
        names,
        accs,
        FIGURE_DIR / "hpo_search.png",
        title="Hyperparameter search (validation accuracy)",
        ylabel="Validation accuracy (%)",
        highlight_index=best_idx,
        figsize=(9.0, 4.4),
    )


def summarize_cv() -> None:
    cv_dir = ROOT / "results" / "cv"
    names = ["baseline", "hpo_best"]
    rows = []
    for name in names:
        path = cv_dir / f"{name}.json"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        rows.append(
            {
                "name": name,
                "mean_accuracy": data["mean_accuracy"],
                "std_accuracy": data["std_accuracy"],
                "mean_loss": data["mean_loss"],
                "std_loss": data["std_loss"],
                "min_accuracy": data["min_accuracy"],
                "max_accuracy": data["max_accuracy"],
                "fold_accuracies": " ".join(
                    f"{fold['val_accuracy']:.4f}" for fold in data["folds"]
                ),
            }
        )
    if not rows:
        print("[skip] no CV results")
        return
    write_csv(
        TABLE_DIR / "cv.csv",
        [
            "name", "mean_accuracy", "std_accuracy", "mean_loss", "std_loss",
            "min_accuracy", "max_accuracy", "fold_accuracies",
        ],
        rows,
    )
    print("\n== 5-fold CV ==")
    for row in rows:
        print(
            f"{row['name']:10s} acc={row['mean_accuracy']:.4f} "
            f"± {row['std_accuracy']:.4f} loss={row['mean_loss']:.4f} "
            f"± {row['std_loss']:.4f}"
        )
    labels = [row["name"] for row in rows]
    means = [row["mean_accuracy"] for row in rows]
    stds = [row["std_accuracy"] for row in rows]
    save_bar_chart(
        labels,
        means,
        FIGURE_DIR / "cv_comparison.png",
        title="5-fold cross-validation over the 50k training set",
        ylabel="Mean validation accuracy (%)",
        errors=stds,
        value_format="{:.2f}",
        highlight_index=len(rows) - 1,
    )
    # Per-fold dot plot.
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for idx, row in enumerate(rows):
        folds = [float(x) * 100.0 for x in row["fold_accuracies"].split()]
        ax.scatter([idx] * len(folds), folds, color="#4C72B0", alpha=0.75, zorder=3)
        mean = row["mean_accuracy"] * 100.0
        std = row["std_accuracy"] * 100.0
        ax.errorbar(
            idx, mean, yerr=std, fmt="D", color="#C44E52", capsize=5, zorder=4,
            label="Mean ± std" if idx == 0 else None,
        )
    ax.set_xticks(range(len(rows)), labels)
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title("5-fold CV: fold accuracies")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "cv_folds.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def summarize_final() -> None:
    eval_path = ROOT / "results" / "final" / "final_eval.json"
    if not eval_path.exists():
        print("[skip] no final evaluation")
        return
    with eval_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for item in data["individual"]:
        rows.append(
            {
                "name": Path(item["checkpoint"]).stem,
                "kind": "single",
                "num_parameters": item["num_parameters"],
                "val_accuracy": item["val"]["accuracy"],
                "val_loss": item["val"]["loss"],
                "val_ece": item["val"]["ece"],
                "test_accuracy": item.get("test", {}).get("accuracy", ""),
                "test_loss": item.get("test", {}).get("loss", ""),
                "test_nll": item.get("test", {}).get("nll", ""),
                "test_ece": item.get("test", {}).get("ece", ""),
                "temperature": 1.0,
            }
        )
    ens = data["ensemble"]
    rows.append(
        {
            "name": f"ensemble_{data['ensemble_method']}"
            + ("_tta" if data.get("tta") else ""),
            "kind": "ensemble",
            "num_parameters": sum(item["num_parameters"] for item in data["individual"]),
            "val_accuracy": ens["val"]["accuracy"],
            "val_loss": ens["val"]["loss"],
            "val_ece": ens["val"]["ece"],
            "test_accuracy": ens.get("test", {}).get("accuracy", ""),
            "test_loss": ens.get("test", {}).get("loss", ""),
            "test_nll": ens.get("test", {}).get("nll", ""),
            "test_ece": ens.get("test", {}).get("ece", ""),
            "temperature": 1.0,
        }
    )
    temp = data["temperature"]
    rows.append(
        {
            "name": f"ensemble_temp_T={temp['value']:.3f}",
            "kind": "calibrated",
            "num_parameters": rows[-1]["num_parameters"],
            "val_accuracy": temp["val"]["accuracy"],
            "val_loss": temp["val"]["loss"],
            "val_ece": temp["val"]["ece"],
            "test_accuracy": temp.get("test", {}).get("accuracy", ""),
            "test_loss": temp.get("test", {}).get("loss", ""),
            "test_nll": temp.get("test", {}).get("nll", ""),
            "test_ece": temp.get("test", {}).get("ece", ""),
            "temperature": temp["value"],
        }
    )
    columns = [
        "name", "kind", "num_parameters", "val_accuracy", "val_loss", "val_ece",
        "test_accuracy", "test_loss", "test_nll", "test_ece", "temperature",
    ]
    write_csv(TABLE_DIR / "final.csv", columns, rows)
    print("\n== Final evaluation ==")
    for row in rows:
        if row["test_accuracy"] != "":
            print(
                f"{row['name']:28s} val_acc={row['val_accuracy']:.4f} "
                f"test_acc={row['test_accuracy']:.4f} "
                f"test_loss={row['test_loss']:.4f} "
                f"test_ece={row['test_ece']:.4f}"
            )
        else:
            print(f"{row['name']:28s} val_acc={row['val_accuracy']:.4f}")

    # If per-seed training histories exist, plot final training curves.
    histories = {}
    for path in sorted((ROOT / "results" / "final").glob("seed*.json")):
        with path.open("r", encoding="utf-8") as f:
            result = json.load(f)
        histories[path.stem] = result["history"]
    if histories:
        save_training_curves(
            histories,
            FIGURE_DIR / "final_training_curves.png",
            title="Final ResNet-18 training - validation accuracy",
            metric="val_accuracy",
        )
        save_training_curves(
            histories,
            FIGURE_DIR / "final_training_curves_loss.png",
            title="Final ResNet-18 training - validation loss",
            metric="val_loss",
            ylabel="Validation loss",
            percent=False,
        )


def main() -> None:
    summarize_studies()
    summarize_hpo()
    summarize_cv()
    summarize_final()
    print("\n[tables]", sorted(str(p.relative_to(ROOT)) for p in TABLE_DIR.glob("*.csv")))


if __name__ == "__main__":
    main()
