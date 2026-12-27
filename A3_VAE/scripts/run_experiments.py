#!/usr/bin/env python3
"""Train the two main models: simple VAE and conditional VAE (CVAE)."""

from __future__ import annotations

import argparse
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
        "latent_dim": 64,
        "hidden_dim": 512,
        "hidden_dim2": 256,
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


def experiments() -> dict[str, dict]:
    return {
        "vae": base_config("vae", model="vae", epochs=50),
        "cvae": base_config(
            "cvae",
            model="cvae",
            epochs=50,
            kl_warmup_epochs=10,
            free_bits=0.25,
            adv_weight=1.0,
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", "vae", "cvae"], default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    exps = experiments()
    selected = list(exps.values()) if args.model == "all" else [exps[args.model]]
    for cfg in selected:
        if Path(cfg["result_path"]).exists() and not args.force:
            print(f"[skip] {cfg['name']} already exists", flush=True)
            continue
        print(f"[run] {cfg['name']}", flush=True)
        train_model(cfg, verbose=True)
        print(f"[done] {cfg['name']}", flush=True)


if __name__ == "__main__":
    main()
