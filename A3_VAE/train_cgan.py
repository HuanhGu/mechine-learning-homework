#!/usr/bin/env python3
"""Train a conditional DCGAN (spectral norm + hinge loss + EMA generator) on CIFAR-10.

Used as an additional comparison for Bonus 1 (conditional GAN vs CVAE/VAE).

Example:
    python train_cgan.py --epochs 40 \
        --save-checkpoint checkpoints/cgan_z128.pt \
        --save-result results/runs/cgan_z128.json
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.cgan import build_cgan
from src.data import make_loaders
from src.utils import save_checkpoint, save_json, set_seed

DEFAULT_CONFIG = {
    "name": "cgan_z128",
    "model": "cgan",
    "latent_dim": 128,
    "g_channels": [256, 128, 64, 32],
    "num_classes": 10,
    "data_dir": "data",
    "val_size": 5000,
    "split_seed": 42,
    "seed": 42,
    "epochs": 40,
    "batch_size": 128,
    "lr": 2e-4,
    "beta1": 0.5,
    "beta2": 0.999,
    "ema_decay": 0.999,
    "augment": True,
    "num_workers": 4,
}


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)


def train_cgan(config: dict | None = None, device=None, verbose: bool = True):
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    set_seed(int(cfg["seed"]))
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    train_loader, _, _ = make_loaders(
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        val_size=cfg["val_size"],
        split_seed=cfg["split_seed"],
        augment=cfg["augment"],
        num_workers=cfg["num_workers"],
        num_classes=cfg["num_classes"],
    )
    model = build_cgan(cfg).to(device)
    opt_g = torch.optim.Adam(
        model.generator.parameters(),
        lr=cfg["lr"],
        betas=(cfg["beta1"], cfg["beta2"]),
    )
    opt_d = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=cfg["lr"],
        betas=(cfg["beta1"], cfg["beta2"]),
    )
    ema = EMA(model.generator, decay=cfg["ema_decay"])
    ema_start = max(1, int(0.1 * cfg["epochs"] * len(train_loader)))
    step = 0
    history = []
    start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        stats = {"d_loss": 0.0, "g_loss": 0.0, "d_real_acc": 0.0, "d_fake_acc": 0.0}
        n_batches = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True) * 2.0 - 1.0
            y = y.to(device, non_blocking=True)
            bs = x.size(0)

            # Discriminator step (hinge loss).
            z = torch.randn(bs, model.latent_dim, device=device)
            with torch.no_grad():
                fake = model.generator(z, y)
            d_real = model.discriminator(x, y)
            d_fake = model.discriminator(fake, y)
            loss_d = F.relu(1.0 - d_real).mean() + F.relu(1.0 + d_fake).mean()
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # Generator step.
            z = torch.randn(bs, model.latent_dim, device=device)
            fake = model.generator(z, y)
            d_fake_for_g = model.discriminator(fake, y)
            loss_g = -d_fake_for_g.mean()
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            step += 1
            if step >= ema_start:
                ema.update(model.generator)

            stats["d_loss"] += loss_d.item()
            stats["g_loss"] += loss_g.item()
            stats["d_real_acc"] += (d_real.detach() > 0).float().mean().item()
            stats["d_fake_acc"] += (d_fake.detach() < 0).float().mean().item()
            n_batches += 1

        row = {k: v / max(1, n_batches) for k, v in stats.items()}
        row["epoch"] = epoch
        history.append(row)
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg["epochs"]):
            print(
                f"[{cfg['name']}] epoch {epoch:3d}/{cfg['epochs']} "
                f"D loss {row['d_loss']:.3f} G loss {row['g_loss']:.3f} "
                f"D(real) acc {row['d_real_acc']:.2f} D(fake) acc {row['d_fake_acc']:.2f}",
                flush=True,
            )

    # Save EMA generator + current discriminator.
    state = {
        f"generator.{k}": v.detach().cpu()
        for k, v in ema.shadow.items()
    }
    state.update(
        {
            f"discriminator.{k}": v.detach().cpu()
            for k, v in model.discriminator.state_dict().items()
        }
    )
    result = {
        "config": cfg,
        "device": str(device),
        "num_params": int(
            sum(p.numel() for p in model.generator.parameters())
            + sum(p.numel() for p in model.discriminator.parameters())
        ),
        "num_params_generator": int(
            sum(p.numel() for p in model.generator.parameters())
        ),
        "history": history,
        "elapsed_sec": time.time() - start,
    }
    if cfg.get("checkpoint_path"):
        save_checkpoint(
            {
                "config": cfg,
                "model_state": state,
                "epoch": cfg["epochs"],
                "note": "generator weights are EMA",
            },
            cfg["checkpoint_path"],
        )
    if cfg.get("result_path"):
        save_json(result, cfg["result_path"])
    return model, result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default=DEFAULT_CONFIG["name"])
    p.add_argument("--latent-dim", type=int, default=DEFAULT_CONFIG["latent_dim"])
    p.add_argument("--data-dir", default=DEFAULT_CONFIG["data_dir"])
    p.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--lr", type=float, default=DEFAULT_CONFIG["lr"])
    p.add_argument("--ema-decay", type=float, default=DEFAULT_CONFIG["ema_decay"])
    p.add_argument("--seed", type=int, default=DEFAULT_CONFIG["seed"])
    p.add_argument("--num-workers", type=int, default=DEFAULT_CONFIG["num_workers"])
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument("--device", default=None)
    p.add_argument("--save-checkpoint", default="checkpoints/cgan_z128.pt")
    p.add_argument("--save-result", default="results/runs/cgan_z128.json")
    args = p.parse_args(argv)
    cfg = {k: v for k, v in vars(args).items() if k not in ("device",)}
    cfg["checkpoint_path"] = args.save_checkpoint
    cfg["result_path"] = args.save_result
    train_cgan(cfg, device=args.device, verbose=True)


if __name__ == "__main__":
    main()
