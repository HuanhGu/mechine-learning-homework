#!/usr/bin/env python3
"""Evaluate the two trained checkpoints (VAE and CVAE)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
NAMES = ["vae", "cvae"]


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
        print(f"[eval] {name}", flush=True)
        cmd = [
            PY,
            str(ROOT / "scripts" / "evaluate_generation.py"),
            "--checkpoint", str(ckpt),
            "--name", name,
            "--num-samples", str(args.num_samples),
            "--output", str(out),
        ]
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
