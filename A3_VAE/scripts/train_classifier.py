#!/usr/bin/env python3
"""Train a small CIFAR-10 classifier used to evaluate generated samples.

The classifier is trained on the same 45k/5k stratified split as the generative
models and evaluated on the official 10k test set. It is only an auxiliary
semantic evaluator (class-conditional accuracy / predicted class distribution).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import SmallCNN
from src.data import get_cifar10_datasets
from src.utils import ensure_dir, save_checkpoint, save_json, set_seed


class CropFlipDataset(Dataset):
    def __init__(self, subset, blur_prob: float = 0.0, blur_max: float = 2.0):
        self.subset = subset
        self.blur_prob = blur_prob
        self.blur_max = blur_max

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        x, y = self.subset[index]
        padded = F.pad(x, (4, 4, 4, 4))
        i = torch.randint(0, 9, (1,)).item()
        j = torch.randint(0, 9, (1,)).item()
        x = padded[:, i : i + 32, j : j + 32]
        if torch.rand(1).item() < 0.5:
            x = torch.flip(x, dims=[2])
        if self.blur_prob > 0 and torch.rand(1).item() < self.blur_prob:
            sigma = 0.3 + torch.rand(1).item() * (self.blur_max - 0.3)
            x = TF.gaussian_blur(x, kernel_size=9, sigma=sigma)
        return x, y


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return {"loss": loss_sum / total, "acc": correct / total, "n": total}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--blur-prob", type=float, default=0.0)
    p.add_argument("--blur-max", type=float, default=2.0)
    p.add_argument("--device", default=None)
    p.add_argument("--save-checkpoint", default="checkpoints/cifar_classifier.pt")
    p.add_argument("--save-result", default="results/classifier.json")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    train_set, val_set, test_set = get_cifar10_datasets(
        data_dir=args.data_dir, val_size=args.val_size, split_seed=args.split_seed
    )
    train_loader = DataLoader(
        CropFlipDataset(
            train_set, blur_prob=args.blur_prob, blur_max=args.blur_max
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set, batch_size=256, shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=256, shuffle=False, num_workers=args.num_workers
    )

    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    best_acc, best_epoch, best_state = -1.0, 0, None
    history = []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        scheduler.step()
        val = evaluate(model, val_loader, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / total,
                "train_acc": correct / total,
                "val": val,
            }
        )
        if val["acc"] > best_acc:
            best_acc = val["acc"]
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        print(
            f"[classifier] epoch {epoch:2d}/{args.epochs} "
            f"train acc {correct / total:.4f} val acc {val['acc']:.4f} "
            + ("*" if epoch == best_epoch else ""),
            flush=True,
        )

    model.load_state_dict(best_state)
    test = evaluate(model, test_loader, device)

    # Also report robustness to blur (for evaluating blurry generated samples).
    blur_test = {}
    for sigma in (1.0, 2.0):
        correct, total = 0, 0
        pred_counts = torch.zeros(10, dtype=torch.long)
        with torch.no_grad():
            for x, y in test_loader:
                x_b = TF.gaussian_blur(x, kernel_size=9, sigma=sigma).to(device)
                y = y.to(device)
                pred = model(x_b).argmax(1)
                correct += (pred == y).sum().item()
                total += y.numel()
                pred_counts += torch.bincount(pred.cpu(), minlength=10)
        blur_test[f"sigma_{sigma:g}"] = {
            "acc": correct / total,
            "marginal_distribution": (pred_counts.float() / total).tolist(),
        }
    result = {
        "config": vars(args),
        "best_epoch": best_epoch,
        "best_val_acc": best_acc,
        "test": test,
        "test_blurred": blur_test,
        "elapsed_sec": time.time() - start,
        "history": history,
    }
    save_checkpoint(
        {
            "model_state": best_state,
            "config": {"num_classes": 10},
            "best_val_acc": best_acc,
            "test_acc": test["acc"],
        },
        args.save_checkpoint,
    )
    save_json(result, args.save_result)
    print(
        f"[classifier] test acc {test['acc']:.4f} (best val {best_acc:.4f}) "
        f"blur-sigma1 acc {blur_test['sigma_1']['acc']:.4f} "
        f"blur-sigma2 acc {blur_test['sigma_2']['acc']:.4f}"
    )
    print(f"[classifier] saved to {args.save_checkpoint}")


if __name__ == "__main__":
    main()
