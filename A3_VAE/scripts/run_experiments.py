#!/usr/bin/env python3
"""Run all VAE / CVAE training experiments defined for the report.

Usage:
    python scripts/run_experiments.py --study all
    python scripts/run_experiments.py --study main
    python scripts/run_experiments.py --study beta
    python scripts/run_experiments.py --study latent
    python scripts/run_experiments.py --study cvae
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.trainer import train_model


def base_config(name: str, **overrides):
    cfg = {
        "name": name,
        "model": "vae",
        "data_dir": str(ROOT / "data"),
        "latent_dim": 128,
        "beta": 1.0,
        "channels": [64, 128, 256, 512],
        "epochs": 50,
        "batch_size": 128,
        "lr": 1e-3,
        "lr_min": 1e-5,
        "scheduler": "cosine",
        "seed": 42,
        "split_seed": 42,
        "num_workers": 4,
        "checkpoint_path": str(ROOT / "checkpoints" / f"{name}.pt"),
        "result_path": str(ROOT / "results" / "runs" / f"{name}.json"),
    }
    cfg.update(overrides)
    return cfg


def experiments() -> dict[str, list[dict]]:
    main = [
        base_config("vae_b1_z128", epochs=50),
        base_config(
            "cvae_z128",
            model="cvae",
            epochs=50,
            kl_warmup_epochs=10,
            free_bits=0.25,
            adv_weight=1.0,
        ),
    ]
    beta = [
        base_config(f"beta_{b:g}", beta=b, epochs=25)
        for b in [0.1, 1.0, 4.0, 16.0]
    ]
    latent = [
        base_config(f"latent_{z}", latent_dim=z, epochs=25)
        for z in [2, 8, 32, 128, 256]
    ]
    cvae = [
        base_config(
            "cvae_z128",
            model="cvae",
            epochs=50,
            kl_warmup_epochs=10,
            free_bits=0.25,
            adv_weight=1.0,
        ),
        base_config(
            "cvae_warmup_z128",
            model="cvae",
            epochs=25,
            kl_warmup_epochs=10,
            free_bits=0.25,
        ),
        base_config("cvae_naive_z128", model="cvae", epochs=50),
    ]
    return {"main": main, "beta": beta, "latent": latent, "cvae": cvae}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study",
        choices=["all", "main", "beta", "latent", "cvae"],
        default="all",
    )
    parser.add_argument("--force", action="store_true", help="re-run existing runs")
    args = parser.parse_args(argv)

    exps = experiments()
    if args.study == "all":
        selected = exps["main"] + exps["beta"] + exps["latent"]
    else:
        selected = exps[args.study]

    # De-duplicate by name (main and cvae overlap when study=all).
    seen = set()
    unique = []
    for cfg in selected:
        if cfg["name"] in seen:
            continue
        seen.add(cfg["name"])
        unique.append(cfg)

    for cfg in unique:
        if Path(cfg["result_path"]).exists() and not args.force:
            print(f"[skip] {cfg['name']} already exists", flush=True)
            continue
        print(f"[run] {cfg['name']} {json.dumps({k: cfg[k] for k in ['model','latent_dim','beta','epochs']})}", flush=True)
        train_model(cfg, verbose=True)
        print(f"[done] {cfg['name']}", flush=True)


if __name__ == "__main__":
    main()
