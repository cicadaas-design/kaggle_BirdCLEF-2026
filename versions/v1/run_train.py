"""
BirdCLEF 2026 — Full training pipeline (CPU ≤ 90 min).

Usage:
    python run_train.py                  # preprocess + train stage 1 & 2
    python run_train.py --skip-preproc   # train only (mels already on disk)
    python run_train.py --stage1-only    # stage 1 only
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.config import NUM_THREADS
from src.utils import Timer
from src.preprocess import run_preprocessing
from src.train import train_stage1, train_stage2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-preproc", action="store_true", help="Skip mel pre-computation")
    parser.add_argument("--stage1-only", action="store_true", help="Only run stage 1")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.set_num_threads(NUM_THREADS)
    device = args.device
    print(f"Device: {device}  |  Threads: {NUM_THREADS}")

    master_timer = Timer(budget_minutes=90)

    # Step 1 — Preprocessing
    if not args.skip_preproc:
        print("\n>>> Step 1: Pre-computing mel spectrograms ...")
        run_preprocessing()
        master_timer.warn_if_low(20)

    # Step 2 — Stage 1 training
    print("\n>>> Step 2: Stage 1 training ...")
    model = train_stage1(device=device)
    master_timer.warn_if_low(15)

    if args.stage1_only:
        print("--stage1-only: stopping after stage 1.")
        master_timer.summary()
        return

    # Step 3 — Stage 2 training
    print("\n>>> Step 3: Stage 2 training ...")
    model, thresholds = train_stage2(model, device=device)
    master_timer.warn_if_low(10)

    master_timer.summary()
    print("Training complete. Run `python run_inference.py` to generate submission.")


if __name__ == "__main__":
    main()
