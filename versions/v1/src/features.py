"""Mel spectrogram + PCEN + VAD.  All as nn.Module for torch.compile compatibility."""
import numpy as np
import torch
import torch.nn as nn
from librosa import filters
from scipy.signal import lfilter

from .config import (
    SR, N_FFT, HOP_LENGTH, N_MELS, FMIN, FMAX, SEGMENT_LEN, IN_CHANNELS,
    PCEN_GAIN, PCEN_BIAS, PCEN_ALPHA, PCEN_DELTA, PCEN_R,
    VAD_THRESHOLD_RATIO, VAD_FRAME_LENGTH, VAD_HOP_LENGTH,
)


# ── PCEN (batch version for inference) ──────────────────────────────
def pcen_batch(mel_spec: torch.Tensor, gain: float = 0.98, bias: float = 2.0,
               alpha: float = 0.8, delta: float = 1.0, r: float = 0.5,
               eps: float = 1e-6) -> torch.Tensor:
    """Per-Channel Energy Normalization — batch-compatible.

    mel_spec: (B, n_mels, T)
    """
    mel_np = mel_spec.detach().cpu().numpy()
    b = [1.0 - gain]
    a = [1.0, -gain]
    M_np = lfilter(b, a, mel_np, axis=-1)
    M = torch.from_numpy(M_np).to(mel_spec.device, dtype=mel_spec.dtype)
    smooth = M + eps
    pcen = (mel_spec / (smooth ** alpha) + delta) ** r - delta ** r
    return pcen + bias


# ── MelExtractor (inference only; training uses pre-computed mels) ──
class MelExtractor(nn.Module):
    """Convert raw audio batch → 3-channel PCEN mel spectrogram.

    All heavy params registered as buffers → works with torch.compile & .to(device).
    """

    def __init__(self, global_mean: np.ndarray = None, global_std: np.ndarray = None):
        super().__init__()
        mel_basis = filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        self.register_buffer("window", torch.hann_window(N_FFT))

        if global_mean is not None:
            self.register_buffer("mean", torch.from_numpy(global_mean).float().view(1, N_MELS, 1))
            self.register_buffer("std", torch.from_numpy(global_std).float().view(1, N_MELS, 1) + 1e-8)
            self._has_stats = True
        else:
            self._has_stats = False

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        audio: (B, T) raw waveform
        returns: (B, 3, N_MELS, T_frames) normalized PCEN mel
        """
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)

        # STFT
        mag = torch.stft(
            audio, n_fft=N_FFT, hop_length=HOP_LENGTH,
            window=self.window, center=True, pad_mode="reflect",
            return_complex=True,
        ).abs()  # (B, fft_bins, frames)

        # Mel projection
        mel = self.mel_basis @ mag  # (B, N_MELS, T)

        # PCEN
        mel = pcen_batch(mel, gain=PCEN_GAIN, bias=PCEN_BIAS,
                         alpha=PCEN_ALPHA, delta=PCEN_DELTA, r=PCEN_R)

        # Global standardization
        if self._has_stats:
            mel = (mel - self.mean) / self.std

        # 3-channel expansion
        mel = mel.unsqueeze(1).repeat(1, IN_CHANNELS, 1, 1)  # (B, 3, N_MELS, T)
        return mel


# ── VAD ─────────────────────────────────────────────────────────────
class VAD:
    """Energy-based voice activity detection — no model needed."""

    def __init__(self, threshold_ratio=VAD_THRESHOLD_RATIO,
                 frame_length=VAD_FRAME_LENGTH, hop_length=VAD_HOP_LENGTH):
        self.threshold_ratio = threshold_ratio
        self.frame_length = frame_length
        self.hop_length = hop_length

    def get_active_regions(self, audio: np.ndarray) -> list:
        """Return list of (start_sample, end_sample) for contiguous active regions."""
        n_frames = (len(audio) - self.frame_length) // self.hop_length + 1
        if n_frames <= 0:
            return [(0, len(audio))]

        frames = np.lib.stride_tricks.as_strided(
            audio, shape=(n_frames, self.frame_length),
            strides=(audio.strides[0] * self.hop_length, audio.strides[0]),
        )
        rms = np.sqrt(np.mean(frames ** 2, axis=1))
        threshold = rms.mean() * self.threshold_ratio
        active = rms > threshold

        regions = []
        in_active = False
        start_frame = 0
        for i, a in enumerate(active):
            if a and not in_active:
                start_frame = i
                in_active = True
            elif not a and in_active:
                regions.append((
                    start_frame * self.hop_length,
                    min(i * self.hop_length + self.frame_length, len(audio)),
                ))
                in_active = False
        if in_active:
            regions.append((start_frame * self.hop_length, len(audio)))
        return regions if regions else [(0, len(audio))]

    def random_crop_active(self, audio: np.ndarray, segment_len: int) -> np.ndarray:
        """Crop a segment_len sample window, biased to active regions."""
        if len(audio) <= segment_len:
            return np.pad(audio, (0, segment_len - len(audio)), mode="reflect")

        regions = self.get_active_regions(audio)
        lengths = [max(0, end - start) for start, end in regions]
        total = sum(lengths)
        probs = np.array(lengths, dtype=float) / total if total > 0 else None
        if probs is None or np.isnan(probs).any():
            chosen = 0
        else:
            chosen = np.random.choice(len(regions), p=probs)
        start, end = regions[chosen]

        if end - start >= segment_len:
            crop_start = np.random.randint(start, end - segment_len + 1)
        else:
            crop_start = np.random.randint(0, max(1, len(audio) - segment_len))
        return audio[crop_start:crop_start + segment_len].copy()


# ── Single-audio mel computation (used by preprocess workers) ───────
def compute_mel_mono(audio: np.ndarray) -> np.ndarray:
    """Compute (N_MELS, T) PCEN mel from a 1-d numpy array."""
    audio_t = torch.from_numpy(audio).float().unsqueeze(0)  # (1, T)
    window = torch.hann_window(N_FFT)
    mag = torch.stft(audio_t, n_fft=N_FFT, hop_length=HOP_LENGTH,
                     window=window, center=True, pad_mode="reflect",
                     return_complex=True).abs()
    mel_basis = filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
    mel_basis_t = torch.from_numpy(mel_basis).float()
    mel = mel_basis_t @ mag  # (1, N_MELS, T)
    pcen = pcen_batch(mel, gain=PCEN_GAIN, bias=PCEN_BIAS,
                      alpha=PCEN_ALPHA, delta=PCEN_DELTA, r=PCEN_R)
    return pcen.squeeze(0).numpy()  # (N_MELS, T)
