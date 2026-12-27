#!/usr/bin/env python3
"""Evaluate every trained checkpoint (VAE/CVAE/CGAN) and save results/eval/*.json."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

NAMES = [
    "vae_b1_z128",
    "cvae_z128",
    "beta_0.1",
    "beta_1",
    "beta_4",
    "beta_16",
    "beta_64",
    "latent_2",
    "latent_8",
    "latent_32",
    "latent_128",
    "latent_256",
    "cgan_z128",
]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true")
    p.add_argument("--num-samples", type=int, default=10000)
    args = p.parse_args(argv)
    for name in NAMES:
        ckpt = ROOT / "checkpoints" / f"{name}.pt"
        out = ROOT / "results" / "eval" / f"{name}.json"
        if not ckpt.exists():
            print(f"[skip] {name}: missing checkpoint", flush=True)
            continue
        if out.exists() and not args.force:
            print(f"[skip] {name}: evaluation exists", flush=True)
            continue
        script = "scripts/evaluate_cgan.py" if name.startswith("cgan") else "scripts/evaluate_generation.py"
        cmd = [
            PY,
            str(ROOT / script),
            "--checkpoint",
            str(ckpt),
            "--name",
            name,
            "--num-samples",
            str(args.num_samples),
            "--output",
            str(out),
        ]
        print(f"[eval] {name}", flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
