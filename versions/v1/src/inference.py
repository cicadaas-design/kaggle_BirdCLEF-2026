"""Batch inference pipeline: stack all windows from one file → single forward pass."""
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
from scipy.ndimage import uniform_filter1d

from .config import (
    TEST_SS_DIR, SAMPLE_SUB, MODEL_DIR, OUTPUT_DIR, PREPROC_DIR,
    SR, SEGMENT_LEN, NUM_CLASSES,
    INFERENCE_STRIDE_SEC, TEMPORAL_SMOOTH_WINDOW, INFERENCE_BATCH_SIZE,
)
from .model import BirdClassifier
from .features import MelExtractor
from .utils import load_audio, Timer


class InferencePipeline:
    """End-to-end inference with batch processing and temporal smoothing."""

    def __init__(self, model_path=None, device="cpu"):
        self.device = device

        # Load model
        ckpt = model_path or (MODEL_DIR / "stage2_best.pt")
        self.model = BirdClassifier().to(device)
        self.model.load_state_dict(torch.load(ckpt, map_location=device))
        self.model.eval()

        # Load MelExtractor with global stats
        mean = np.load(PREPROC_DIR / "mel_mean.npy")
        std = np.load(PREPROC_DIR / "mel_std.npy")
        self.mel_fn = MelExtractor(mean, std).to(device)
        self.mel_fn.eval()

        # Per-class thresholds
        thr_path = MODEL_DIR / "thresholds.npy"
        self.thresholds = np.load(thr_path) if thr_path.exists() else np.full(NUM_CLASSES, 0.5)

        self.stride_samples = INFERENCE_STRIDE_SEC * SR

    @torch.no_grad()
    def predict_file(self, filepath):
        """Batch-infer all windows for one soundscape."""
        audio = load_audio(filepath, SR)
        fname = Path(filepath).stem
        total_len = len(audio)

        # Collect all windows
        windows, row_ids = [], []
        for start in range(0, total_len - SEGMENT_LEN + 1, self.stride_samples):
            seg = audio[start:start + SEGMENT_LEN]
            windows.append(torch.from_numpy(seg).float())
            row_ids.append(f"{fname}_{start}")

        if not windows:
            return {}

        # Batch forward in chunks
        all_probs = []
        for i in range(0, len(windows), INFERENCE_BATCH_SIZE):
            chunk = torch.stack(windows[i:i + INFERENCE_BATCH_SIZE]).to(self.device)
            mels = self.mel_fn(chunk)            # (chunk, 3, N_MELS, T)
            logits = self.model(mels)            # (chunk, 206)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)

        probs = np.concatenate(all_probs, axis=0)  # (N, 206)

        # Temporal smoothing (moving average along time axis)
        if TEMPORAL_SMOOTH_WINDOW > 1 and probs.shape[0] >= TEMPORAL_SMOOTH_WINDOW:
            for c in range(NUM_CLASSES):
                probs[:, c] = uniform_filter1d(probs[:, c].astype(np.float64),
                                                size=TEMPORAL_SMOOTH_WINDOW)

        return {rid: probs[j] for j, rid in enumerate(row_ids)}

    def run(self):
        timer = Timer()
        timer.start("inference")

        test_files = sorted(Path(TEST_SS_DIR).glob("*.ogg"))
        if not test_files:
            test_files = sorted(Path(TEST_SS_DIR).glob("*/*.ogg"))
        print(f"Found {len(test_files)} test files")

        sub = pd.read_csv(SAMPLE_SUB)
        class_cols = [c for c in sub.columns if c != "row_id"]

        all_preds = {}
        for fpath in tqdm(test_files, desc="Inference"):
            file_preds = self.predict_file(str(fpath))
            all_preds.update(file_preds)

        # Fill submission
        for idx, row_id in enumerate(tqdm(sub["row_id"], desc="Building submission")):
            if row_id in all_preds:
                probs = all_preds[row_id]
                if len(probs) >= len(class_cols):
                    sub.iloc[idx, 1:] = probs[:len(class_cols)]

        out_path = OUTPUT_DIR / "submission.csv"
        sub.to_csv(out_path, index=False)

        timer.stop("inference")
        print(f"\nInference done ({timer.elapsed('inference')/60:.1f} min)")
        print(f"Submission saved to {out_path}")
        return sub
