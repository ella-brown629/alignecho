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


