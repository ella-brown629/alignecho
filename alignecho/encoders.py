"""Two-tower encoders that map audio and text into a shared embedding space.

The audio tower consumes either log-mel spectrograms or pre-extracted
self-supervised (SSL) frame features and pools them into a single utterance
vector. The text tower wraps a HuggingFace transformer and pools token
hidden states. Both towers project into a common dimension so that cosine
similarity is meaningful across modalities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # transformers is optional at import time so that the numpy-only
    # utilities (align / retrieval) can be used without a heavy install.
    from transformers import AutoModel, AutoTokenizer

    _HAS_TRANSFORMERS = True
except Exception:  # pragma: no cover - exercised only without transformers
    AutoModel = None
    AutoTokenizer = None
    _HAS_TRANSFORMERS = False


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Mean-pool ``x`` (B, T, D) over time using a boolean/float ``mask`` (B, T).

    Frames where ``mask`` is zero are excluded from the average. When ``mask``
    is ``None`` we fall back to a plain mean over the time axis.
    """
    if mask is None:
        return x.mean(dim=1)
    mask = mask.to(x.dtype)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    pooled = (x * mask.unsqueeze(-1)).sum(dim=1) / denom
    return pooled


class ConvSubsampler(nn.Module):
    """Strided 1-D conv stack that downsamples the audio time axis by 4x.

    Keeps the receptive field small but cheap; this is the workhorse front end
    when feeding raw log-mel frames (typically 80 mels @ 100 Hz).
    """

    def __init__(self, in_dim: int, hidden: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, hidden, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=5, stride=2, padding=2)
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, in_dim) -> (B, in_dim, T) for conv1d
        x = x.transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.transpose(1, 2)  # back to (B, T', hidden)
        x = self.norm(x)
        return self.drop(x)

    def out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        """Propagate input frame counts through the two stride-2 convs."""
        for _ in range(2):
            lengths = torch.div(lengths + 1, 2, rounding_mode="floor")
        return lengths


