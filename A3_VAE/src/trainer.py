"""Training loop for VAE / CVAE on CIFAR-10."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import make_loaders
from .losses import vae_loss
from .metrics import psnr_per_image
from .models import build_model, count_parameters
from .utils import save_checkpoint, save_json, set_seed

DEFAULT_CONFIG = {
    "model": "vae",
    "latent_dim": 128,
    "beta": 1.0,
    "channels": [64, 128, 256, 512],
    "hidden_dim": 512,
    "num_classes": 10,
    "embed_dim": 32,
    "cond_channels": 16,
    "data_dir": "data",
    "val_size": 5000,
    "split_seed": 42,
    "seed": 42,
    "epochs": 50,
    "batch_size": 128,
    "lr": 1e-3,
    "lr_min": 1e-5,
    "weight_decay": 0.0,
    "scheduler": "cosine",
    "augment": False,
    "num_workers": 4,
    "kl_warmup_epochs": 0,
    "free_bits": 0.0,
    "adv_weight": 0.0,
}


def _train_epoch(
    model,
    loader,
    optimizer,
    beta: float,
    device,
    free_bits: float = 0.0,
    adv_weight: float = 0.0,
):
    model.train()
    totals = {
        "loss": 0.0,
        "recon": 0.0,
        "kl": 0.0,
        "recon_pixel": 0.0,
        "adv_loss": 0.0,
        "adv_acc": 0.0,
    }
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, mu, logvar, z = model(x, y)
        loss, parts = vae_loss(logits, x, mu, logvar, beta=beta, free_bits=free_bits)
        if adv_weight > 0.0 and model.conditional:
            from .models import grad_reverse

            aux_logits = model.label_head(grad_reverse(mu, 1.0))
            adv_loss = F.cross_entropy(aux_logits, y)
            loss = loss + adv_weight * adv_loss
            totals["adv_loss"] += adv_loss.item() * x.size(0)
            totals["adv_acc"] += (
                (aux_logits.argmax(1) == y).float().mean().item() * x.size(0)
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        totals["loss"] += loss.item() * bs
        totals["recon"] += parts["recon"].item() * bs
        totals["kl"] += parts["kl"].item() * bs
        totals["recon_pixel"] += parts["recon_pixel"].item() * bs
        n += bs
    return {k: v / max(1, n) for k, v in totals.items()}


@torch.no_grad()
def _validate(model, loader, beta: float, device):
    model.eval()
    totals = {
        "loss": 0.0,
        "recon": 0.0,
        "kl": 0.0,
        "recon_pixel": 0.0,
        "mse": 0.0,
        "psnr": 0.0,
    }
    n = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits, mu, logvar, _ = model(x, y)
        loss, parts = vae_loss(logits, x, mu, logvar, beta=beta)
        probs = torch.sigmoid(logits)
        mse = F.mse_loss(probs, x, reduction="none").mean()
        psnr, _ = psnr_per_image(x, probs)
        bs = x.size(0)
        totals["loss"] += loss.item() * bs
        totals["recon"] += parts["recon"].item() * bs
        totals["kl"] += parts["kl"].item() * bs
        totals["recon_pixel"] += parts["recon_pixel"].item() * bs
        totals["mse"] += mse.item() * bs
        totals["psnr"] += psnr.item() * bs
        n += bs
    return {k: v / max(1, n) for k, v in totals.items()}


def train_model(
    config: dict | None = None,
    device: str | torch.device | None = None,
    verbose: bool = True,
):
    """Train a VAE/CVAE and return the result dictionary.

    The checkpoint of the best validation-ELBO epoch is saved when
    ``checkpoint_path`` is given in the config.
    """
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    set_seed(int(cfg["seed"]))

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    train_loader, val_loader, _ = make_loaders(
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        val_size=cfg["val_size"],
        split_seed=cfg["split_seed"],
        augment=cfg["augment"],
        num_workers=cfg["num_workers"],
        num_classes=cfg["num_classes"],
    )
    model = build_model(cfg).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    if cfg["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["epochs"], eta_min=cfg["lr_min"]
        )
    elif cfg["scheduler"] == "constant":
        scheduler = None
    else:
        raise ValueError(f"unknown scheduler: {cfg['scheduler']}")

    start_time = time.time()
    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(1, cfg["epochs"] + 1):
        warmup = int(cfg.get("kl_warmup_epochs", 0))
        beta_eff = (
            cfg["beta"] * min(1.0, epoch / warmup) if warmup > 0 else cfg["beta"]
        )
        train_metrics = _train_epoch(
            model,
            train_loader,
            optimizer,
            beta_eff,
            device,
            free_bits=float(cfg.get("free_bits", 0.0)),
            adv_weight=float(cfg.get("adv_weight", 0.0)),
        )
        val_metrics = _validate(model, val_loader, cfg["beta"], device)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": lr,
            "beta_eff": beta_eff,
            "train": train_metrics,
            "val": val_metrics,
        }
        history.append(row)

        improved = val_metrics["loss"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == cfg["epochs"]):
            print(
                f"[{cfg.get('name', cfg['model'])}] epoch {epoch:3d}/{cfg['epochs']} "
                f"train {train_metrics['loss']:.2f} "
                f"(recon {train_metrics['recon']:.2f}, kl {train_metrics['kl']:.2f}) "
                f"val {val_metrics['loss']:.2f} "
                f"(recon {val_metrics['recon']:.2f}, kl {val_metrics['kl']:.2f}, "
                f"psnr {val_metrics['psnr']:.2f} dB) lr {lr:.2e}"
                + (" *" if improved else ""),
                flush=True,
            )

    elapsed = time.time() - start_time
    assert best_state is not None
    model.load_state_dict(best_state)
    result = {
        "config": cfg,
        "device": str(device),
        "num_params": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "elapsed_sec": elapsed,
        "history": history,
        "final_val": history[best_epoch - 1]["val"],
    }

    ckpt_path = cfg.get("checkpoint_path")
    if ckpt_path:
        save_checkpoint(
            {
                "config": cfg,
                "model_state": best_state,
                "epoch": best_epoch,
                "best_val_loss": best_val_loss,
            },
            ckpt_path,
        )
    result_path = cfg.get("result_path")
    if result_path:
        save_json(result, result_path)
    return model, result
