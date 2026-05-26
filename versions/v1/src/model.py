"""EfficientNet-B0 + GeM pooling + classifier head.  With optional torch.compile."""
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import torch.nn as nn
import timm

from .config import (
    BACKBONE, PRETRAINED, NUM_CLASSES, IN_CHANNELS, N_MELS,
    GEM_P, DROPOUT, CLASSIFIER_HIDDEN, USE_TORCH_COMPILE, TORCH_COMPILE_MODE,
)


class GeM(nn.Module):
    """Generalized Mean Pooling: (avg |x|^p)^(1/p)."""

    def __init__(self, p: float = 3.0):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(min=1e-6)
        return x.clamp(min=1e-6).pow(p).mean(dim=[-2, -1]).pow(1.0 / p)


class BirdClassifier(nn.Module):
    """EfficientNet-B0 + GeM + 206-class head. 3ch input reuses ImageNet conv1."""

    def __init__(self, pretrained: bool = None):
        super().__init__()
        use_pretrained = PRETRAINED if pretrained is None else pretrained
        self.backbone = timm.create_model(BACKBONE, pretrained=use_pretrained, num_classes=0)
        # Replace global pool
        if hasattr(self.backbone, "global_pool"):
            self.backbone.global_pool = nn.Identity()
        num_feat = self._infer_feature_dim()
        self.gem = GeM(p=GEM_P)
        self.classifier = nn.Sequential(
            nn.Linear(num_feat, CLASSIFIER_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT),
            nn.Linear(CLASSIFIER_HIDDEN, NUM_CLASSES),
        )

    def _infer_feature_dim(self) -> int:
        self.backbone.eval()
        with torch.no_grad():
            dummy = torch.randn(2, IN_CHANNELS, N_MELS, 313)
            x = self.backbone.forward_features(dummy)
            return x.shape[1]

    def forward(self, mel_3ch: torch.Tensor) -> torch.Tensor:
        """mel_3ch: (B, 3, N_MELS, T). Returns: (B, 206) logits."""
        feat = self.backbone.forward_features(mel_3ch)  # (B, C, H, W)
        pooled = self.gem(feat)                          # (B, C)
        return self.classifier(pooled)                   # (B, 206)


def wrap_compile(model: nn.Module) -> nn.Module:
    """Try torch.compile; return original model on failure."""
    if not USE_TORCH_COMPILE:
        return model
    try:
        compiled = torch.compile(model, mode=TORCH_COMPILE_MODE)
        # Warm-up: trigger JIT compilation
        dummy = torch.randn(4, IN_CHANNELS, N_MELS, 313)
        with torch.no_grad():
            _ = compiled(dummy)
        print("torch.compile: OK")
        return compiled
    except Exception as e:
        print(f"torch.compile unavailable ({e}), using eager mode")
        return model
