"""
Datasets that load pre-computed Mel spectrograms from disk.

PrecomputedMelDataset — individual recordings (stage 1)
PrecomputedSSDataset — soundscape segments (stage 2)
"""
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

from .config import N_MELS, IN_CHANNELS


class PrecomputedMelDataset(Dataset):
    """Loads pre-computed mel .npy files. Supports MixUp in mel space."""

    def __init__(self, npy_dir, is_train=True, mixup_alpha=0.2,
                 global_mean=None, global_std=None):
        self.is_train = is_train
        self.mixup_alpha = mixup_alpha
        self.mean = torch.from_numpy(global_mean).float().view(N_MELS, 1) if global_mean is not None else None
        self.std = torch.from_numpy(global_std).float().view(N_MELS, 1) if global_std is not None else None

        # Collect (mel_path, label_path) pairs
        npy_dir = Path(npy_dir)
        self.samples = []
        for f in sorted(npy_dir.rglob("*.npy")):
            if "_label" in f.name or "_label" in str(f):
                continue
            label_f = f.parent / f.name.replace(".npy", "_label.npy")
            if label_f.exists():
                self.samples.append((str(f), str(label_f)))
        print(f"  Loaded {len(self.samples)} samples from {npy_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        mel = torch.from_numpy(np.load(self.samples[idx][0])).float()  # (N_MELS, T)
        label = torch.from_numpy(np.load(self.samples[idx][1])).float()  # (206,)

        # Global normalisation
        if self.mean is not None:
            mel = (mel - self.mean) / (self.std + 1e-8)

        # MixUp in mel space (training only)
        if self.is_train and self.mixup_alpha > 0 and torch.rand(1).item() < 0.5:
            idx2 = torch.randint(0, len(self.samples), (1,)).item()
            mel2 = torch.from_numpy(np.load(self.samples[idx2][0])).float()
            label2 = torch.from_numpy(np.load(self.samples[idx2][1])).float()
            if self.mean is not None:
                mel2 = (mel2 - self.mean) / (self.std + 1e-8)
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            mel = lam * mel + (1 - lam) * mel2
            label = lam * label + (1 - lam) * label2

        # Expand to 3 channels
        mel = mel.unsqueeze(0).repeat(IN_CHANNELS, 1, 1)  # (3, N_MELS, T)
        return mel, label


class PrecomputedSSDataset(Dataset):
    """Loads pre-computed soundscape mel segments."""

    def __init__(self, npy_dir, is_train=True, mixup_alpha=0.2,
                 global_mean=None, global_std=None):
        self.is_train = is_train
        self.mixup_alpha = mixup_alpha
        self.mean = torch.from_numpy(global_mean).float().view(N_MELS, 1) if global_mean is not None else None
        self.std = torch.from_numpy(global_std).float().view(N_MELS, 1) if global_std is not None else None

        npy_dir = Path(npy_dir)
        self.samples = []
        for f in sorted(npy_dir.glob("*.npy")):
            if "_label" in f.name:
                continue
            label_f = f.parent / f.name.replace(".npy", "_label.npy")
            if label_f.exists():
                self.samples.append((str(f), str(label_f)))
        print(f"  Loaded {len(self.samples)} SS samples from {npy_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        mel = torch.from_numpy(np.load(self.samples[idx][0])).float()
        label = torch.from_numpy(np.load(self.samples[idx][1])).float()
        if self.mean is not None:
            mel = (mel - self.mean) / (self.std + 1e-8)

        if self.is_train and self.mixup_alpha > 0 and torch.rand(1).item() < 0.5:
            idx2 = torch.randint(0, len(self.samples), (1,)).item()
            mel2 = torch.from_numpy(np.load(self.samples[idx2][0])).float()
            label2 = torch.from_numpy(np.load(self.samples[idx2][1])).float()
            if self.mean is not None:
                mel2 = (mel2 - self.mean) / (self.std + 1e-8)
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
            mel = lam * mel + (1 - lam) * mel2
            label = lam * label + (1 - lam) * label2

        mel = mel.unsqueeze(0).repeat(IN_CHANNELS, 1, 1)
        return mel, label
