#!/usr/bin/env python3
"""Train a VAE or conditional VAE on CIFAR-10.

Examples:
    python train.py --model vae --latent-dim 128 --beta 1.0 --epochs 50 \
        --save-checkpoint checkpoints/vae_b1_z128.pt \
        --save-result results/runs/vae_b1_z128.json

    python train.py --model cvae --latent-dim 128 --epochs 50 \
        --save-checkpoint checkpoints/cvae_z128.pt \
        --save-result results/runs/cvae_z128.json
"""

from __future__ import annotations

import argparse

import torch

from src.trainer import DEFAULT_CONFIG, train_model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default=None, help="run name used in logs")
    p.add_argument("--model", choices=["vae", "cvae"], default=DEFAULT_CONFIG["model"])
    p.add_argument("--data-dir", default=DEFAULT_CONFIG["data_dir"])
    p.add_argument("--latent-dim", type=int, default=DEFAULT_CONFIG["latent_dim"])
    p.add_argument("--beta", type=float, default=DEFAULT_CONFIG["beta"])
    p.add_argument("--hidden-dim", type=int, default=DEFAULT_CONFIG["hidden_dim"])
    p.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    p.add_argument("--lr-min", type=float, default=DEFAULT_CONFIG["lr_min"])
    p.add_argument("--weight-decay", type=float, default=DEFAULT_CONFIG["weight_decay"])
    p.add_argument(
        "--scheduler",
        choices=["cosine", "constant"],
        default=DEFAULT_CONFIG["scheduler"],
    )
    p.add_argument("--augment", action="store_true", help="random horizontal flip")
    p.add_argument(
        "--kl-warmup-epochs",
        type=int,
        default=DEFAULT_CONFIG["kl_warmup_epochs"],
        help="linearly ramp beta from 0 to beta over this many epochs",
    )
    p.add_argument(
        "--free-bits",
        type=float,
        default=DEFAULT_CONFIG["free_bits"],
        help="free nats per latent dimension (0 disables)",
    )
    p.add_argument(
        "--adv-weight",
        type=float,
        default=DEFAULT_CONFIG["adv_weight"],
        help="weight of gradient-reversal label predictor (CVAE only; 0 disables)",
    )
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
    config = {k: v for k, v in vars(args).items() if k not in ("device", "save_checkpoint", "save_result", "name")}
    config["kl_warmup_epochs"] = args.kl_warmup_epochs
    config["free_bits"] = args.free_bits
    config["adv_weight"] = args.adv_weight
    config["checkpoint_path"] = args.save_checkpoint
    config["result_path"] = args.save_result
    config["name"] = args.name or args.model
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_model(config, device=device, verbose=True)


if __name__ == "__main__":
    main()
