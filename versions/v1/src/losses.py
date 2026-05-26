"""Asymmetric Loss for multi-label classification with severe class imbalance."""
import torch
import torch.nn as nn

from .config import ASL_GAMMA_NEG, ASL_GAMMA_POS, ASL_CLIP


class AsymmetricLoss(nn.Module):
    """ASL from Ben-Baruch et al. (2021).

    gamma_neg >> gamma_pos: heavily down-weight easy negatives.
    clip: probability ceiling to discard very-easy negatives entirely.
    """

    def __init__(self, gamma_neg=ASL_GAMMA_NEG, gamma_pos=ASL_GAMMA_POS,
                 clip=ASL_CLIP, reduction="mean"):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        pos = targets
        neg = 1.0 - targets

        # Positive part
        pos_loss = pos * ((1.0 - probs) ** self.gamma_pos) * torch.log(probs.clamp(min=1e-8))

        # Negative part with clipping
        probs_clipped = probs.clamp(max=self.clip)
        neg_loss = neg * (probs_clipped ** self.gamma_neg) * torch.log((1.0 - probs_clipped).clamp(min=1e-8))

        loss = -pos_loss - neg_loss
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()
