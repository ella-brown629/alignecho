"""Contrastive objectives for audio-text alignment.

The primary loss is symmetric InfoNCE (a.k.a. the CLIP loss): given a batch of
matched audio/text embeddings, every audio should retrieve its paired text and
vice versa. We also expose a couple of variants that are handy for ablations.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def info_nce(logits: torch.Tensor,
             targets: Optional[torch.Tensor] = None,
             label_smoothing: float = 0.0) -> torch.Tensor:
    """Symmetric InfoNCE over a similarity ``logits`` matrix ``(B, B)``.

    The diagonal is assumed to hold positive pairs. We average the
    audio->text and text->audio cross-entropy terms. ``targets`` can override
    the default ``arange(B)`` assignment when a batch contains duplicate
    captions that should be treated as positives elsewhere -- though for the
    common case it is left ``None``.
    """
    b = logits.size(0)
    if targets is None:
        targets = torch.arange(b, device=logits.device)
    loss_a = F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
    loss_t = F.cross_entropy(logits.t(), targets, label_smoothing=label_smoothing)
    return 0.5 * (loss_a + loss_t)


class InfoNCELoss(nn.Module):
    """Module wrapper so the loss can carry config and live in a model tree."""

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor,
                targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        return info_nce(logits, targets, self.label_smoothing)


def _pairwise_cosine(a: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    t = F.normalize(t, dim=-1)
    return a @ t.t()


class TripletMarginLoss(nn.Module):
    """Hardest-negative triplet loss, kept around for baseline comparisons.

    For each anchor we mine the single hardest negative within the batch
    (max-violating), which empirically trains faster than random negatives on
    small batches. Both retrieval directions are summed.
    """

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin

    def forward(self, audio_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        sim = _pairwise_cosine(audio_emb, text_emb)  # (B, B)
        pos = sim.diag().view(-1, 1)
        # mask the diagonal so positives are never picked as negatives
        eye = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
        neg = sim.masked_fill(eye, float("-inf"))

        # audio anchor: cost of caption retrieval
        cost_t = (self.margin + neg - pos).clamp_min(0)
        # text anchor: cost of audio retrieval (transpose)
        cost_a = (self.margin + neg.t() - pos.t()).clamp_min(0)
        hard_t = cost_t.max(dim=1)[0]
        hard_a = cost_a.max(dim=1)[0]
        return (hard_t.mean() + hard_a.mean())


class HybridContrastiveLoss(nn.Module):
    """Convex combination of InfoNCE and triplet, controlled by ``alpha``.

    alpha=1 -> pure InfoNCE, alpha=0 -> pure triplet. The triplet term works on
    raw (unscaled) embeddings while InfoNCE uses the temperature-scaled logits,
    so callers must pass both.
    """

    def __init__(self, alpha: float = 0.8, margin: float = 0.2,
                 label_smoothing: float = 0.0):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        self.alpha = alpha
        self.nce = InfoNCELoss(label_smoothing)
        self.triplet = TripletMarginLoss(margin)

    def forward(self, logits, audio_emb, text_emb):
        l_nce = self.nce(logits)
        if self.alpha >= 1.0:
            return l_nce
        l_tri = self.triplet(audio_emb, text_emb)
        return self.alpha * l_nce + (1.0 - self.alpha) * l_tri


def alignment_accuracy(logits: torch.Tensor) -> torch.Tensor:
    """Top-1 diagonal accuracy of a batch similarity matrix (a sanity metric)."""
    b = logits.size(0)
    targets = torch.arange(b, device=logits.device)
    pred_a = logits.argmax(dim=1)
    pred_t = logits.argmax(dim=0)
    acc_a = (pred_a == targets).float().mean()
    acc_t = (pred_t == targets).float().mean()
    return 0.5 * (acc_a + acc_t)
