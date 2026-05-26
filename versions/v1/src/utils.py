"""Timer, audio loading, and label-mapping utilities."""
import time
import numpy as np
import pandas as pd
from pathlib import Path
from collections import OrderedDict

# ── Timer ───────────────────────────────────────────────────────────
class Timer:
    """Precise timing with budget tracking for the 90-minute limit."""

    def __init__(self, budget_minutes: float = 90.0):
        self.budget = budget_minutes * 60.0
        self.records = OrderedDict()
        self._t0 = time.time()

    def start(self, name: str):
        self.records[name] = {"start": time.time(), "end": None}

    def stop(self, name: str):
        if name in self.records:
            self.records[name]["end"] = time.time()

    def elapsed(self, name: str = None) -> float:
        if name is None:
            return time.time() - self._t0
        rec = self.records.get(name)
        if rec is None or rec["end"] is None:
            return 0.0
        return rec["end"] - rec["start"]

    def budget_left(self) -> float:
        return self.budget - (time.time() - self._t0)

    def warn_if_low(self, threshold_min: float = 10.0):
        left = self.budget_left()
        if left < threshold_min * 60:
            print(f"[TIMER WARNING] Only {left/60:.1f} min remaining!")

    def summary(self):
        print("\n" + "=" * 50)
        print("TIMING SUMMARY")
        print("=" * 50)
        total = 0.0
        for name, rec in self.records.items():
            if rec["end"] is not None:
                dur = rec["end"] - rec["start"]
                total += dur
                print(f"  {name:30s} {dur/60:6.1f} min")
        print(f"  {'─' * 36}")
        print(f"  {'Total accounted':30s} {total/60:6.1f} min")
        print(f"  {'Wall-clock elapsed':30s} {(time.time()-self._t0)/60:6.1f} min")
        print(f"  {'Budget remaining':30s} {self.budget_left()/60:6.1f} min")


# ── Audio loading ───────────────────────────────────────────────────
def load_audio(filepath, target_sr: int = 32000) -> np.ndarray:
    """Load OGG audio. Tries torchaudio first (faster), falls back to soundfile."""
    try:
        import torchaudio
        waveform, sr = torchaudio.load(str(filepath))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0)  # stereo → mono
        waveform = waveform.numpy()
    except Exception:
        import soundfile as sf
        waveform, sr = sf.read(str(filepath), dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform[:, 0]

    if sr != target_sr:
        import librosa
        waveform = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)

    return waveform.astype("float32")


# ── Label mapping ───────────────────────────────────────────────────
def build_label_map(train_csv_path) -> dict:
    """Map primary_label strings → integer indices 0..205."""
    df = pd.read_csv(train_csv_path)
    labels = sorted(df["primary_label"].unique())
    label_to_idx = {str(l): i for i, l in enumerate(labels)}
    # Also register secondary_labels
    for sec in df["secondary_labels"].dropna():
        for lbl in str(sec).strip("[]").split(","):
            lbl = lbl.strip().strip("'\"")
            if lbl and lbl not in label_to_idx:
                label_to_idx[lbl] = len(label_to_idx)
    return label_to_idx


def labels_to_multihot(raw: str, label_to_idx: dict, num_classes: int = 206) -> np.ndarray:
    """Convert semicolon-separated label string → multi-hot vector."""
    vec = np.zeros(num_classes, dtype=np.float32)
    for lbl in str(raw).split(";"):
        lbl = lbl.strip()
        if lbl in label_to_idx:
            idx = label_to_idx[lbl]
            if idx < num_classes:
                vec[idx] = 1.0
    return vec
