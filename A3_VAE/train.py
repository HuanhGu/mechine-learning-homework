#!/usr/bin/env python3
"""Train a simple VAE or conditional VAE (fully-connected) on CIFAR-10.

Examples:
    python train.py --model vae --latent-dim 64 --epochs 50 \
        --save-checkpoint checkpoints/vae.pt --save-result results/runs/vae.json

    python train.py --model cvae --latent-dim 64 --epochs 50 \
        --kl-warmup-epochs 10 --free-bits 0.25 --adv-weight 1.0 \
        --save-checkpoint checkpoints/cvae.pt --save-result results/runs/cvae.json
"""

from __future__ import annotations

import argparse

import torch

from src.trainer import DEFAULT_CONFIG, train_model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default=None)
    p.add_argument("--model", choices=["vae", "cvae"], default="vae")
    p.add_argument("--data-dir", default=DEFAULT_CONFIG["data_dir"])
    p.add_argument("--latent-dim", type=int, default=DEFAULT_CONFIG["latent_dim"])
    p.add_argument("--hidden-dim", type=int, default=DEFAULT_CONFIG["hidden_dim"])
    p.add_argument("--hidden-dim2", type=int, default=DEFAULT_CONFIG["hidden_dim2"])
    p.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    p.add_argument("--lr-min", type=float, default=DEFAULT_CONFIG["lr_min"])
    p.add_argument(
        "--scheduler", choices=["cosine", "constant"], default=DEFAULT_CONFIG["scheduler"]
    )
    p.add_argument(
        "--kl-warmup-epochs", type=int, default=DEFAULT_CONFIG["kl_warmup_epochs"]
    )
    p.add_argument("--free-bits", type=float, default=DEFAULT_CONFIG["free_bits"])
    p.add_argument("--adv-weight", type=float, default=DEFAULT_CONFIG["adv_weight"])
    p.add_argument("--val-size", type=int, default=DEFAULT_CONFIG["val_size"])
    p.add_argument("--split-seed", type=int, default=DEFAULT_CONFIG["split_seed"])
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    p.add_argument("--num-workers", type=int, default=DEFAULT_CONFIG["num_workers"])
    p.add_argument("--device", default=None)
    p.add_argument("--save-checkpoint", default=None)
    p.add_argument("--save-result", default=None)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = {
        k: v
        for k, v in vars(args).items()
        if k not in ("device", "save_checkpoint", "save_result", "name")
    }
    config["checkpoint_path"] = args.save_checkpoint
    config["result_path"] = args.save_result
    config["name"] = args.name or args.model
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_model(config, device=device, verbose=True)


if __name__ == "__main__":
    main()
