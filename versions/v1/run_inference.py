"""
BirdCLEF 2026 — Inference only.

Usage:
    python run_inference.py
    python run_inference.py --model output/models/stage2_best.pt
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.config import NUM_THREADS
from src.inference import InferencePipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Path to checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    torch.set_num_threads(NUM_THREADS)
    device = args.device

    pipeline = InferencePipeline(model_path=args.model, device=device)
    pipeline.run()


if __name__ == "__main__":
    main()
