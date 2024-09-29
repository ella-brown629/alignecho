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


@dataclass
class AudioEncoderConfig:
    in_dim: int = 80
    hidden: int = 256
    proj_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    ffn_dim: int = 1024
    dropout: float = 0.1
    use_subsampler: bool = True


class AudioEncoder(nn.Module):
    """Mel/SSL -> transformer encoder -> mean pool -> projection.

    Accepts a frame tensor ``(B, T, in_dim)`` and an optional ``lengths``
    vector ``(B,)`` giving the number of valid frames per item. Returns an
    L2-normalisable utterance embedding of size ``proj_dim``.
    """

    def __init__(self, cfg: AudioEncoderConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.use_subsampler:
            self.subsampler = ConvSubsampler(cfg.in_dim, cfg.hidden, cfg.dropout)
            enc_in = cfg.hidden
        else:
            self.subsampler = None
            enc_in = cfg.in_dim
        self.input_proj = nn.Linear(enc_in, cfg.hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.ffn_dim,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.num_layers)
        self.proj = nn.Linear(cfg.hidden, cfg.proj_dim)

    def _build_pad_mask(self, lengths: Optional[torch.Tensor], t: int,
                        device: torch.device) -> Optional[torch.Tensor]:
        if lengths is None:
            return None
        idx = torch.arange(t, device=device).unsqueeze(0)
        # True where padded (transformer expects True == ignore)
        return idx >= lengths.unsqueeze(1)

    def forward(self, feats: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.subsampler is not None:
            feats = self.subsampler(feats)
            if lengths is not None:
                lengths = self.subsampler.out_lengths(lengths)
        h = self.input_proj(feats)
        pad_mask = self._build_pad_mask(lengths, h.size(1), h.device)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        # mean-pool over valid frames
        keep = None if pad_mask is None else (~pad_mask)
        pooled = masked_mean(h, keep)
        return self.proj(pooled)


@dataclass
class TextEncoderConfig:
    model_name: str = "distilbert-base-uncased"
    proj_dim: int = 256
    max_length: int = 64
    pooling: str = "mean"  # one of {"mean", "cls"}
    freeze_backbone: bool = False


class TextEncoder(nn.Module):
    """HuggingFace transformer -> pooling -> projection into the shared space."""

    def __init__(self, cfg: TextEncoderConfig):
        super().__init__()
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "transformers is required for TextEncoder; install with "
                "`pip install transformers`"
            )
        self.cfg = cfg
        self.backbone = AutoModel.from_pretrained(cfg.model_name)
        hidden = self.backbone.config.hidden_size
        self.proj = nn.Linear(hidden, cfg.proj_dim)
        if cfg.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state  # (B, L, H)
        if self.cfg.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            pooled = masked_mean(hidden, attention_mask)
        return self.proj(pooled)


class AlignEchoModel(nn.Module):
    """Bundles the two towers plus a learnable temperature (logit scale).

    The temperature is parameterised in log-space following CLIP; this keeps
    the optimisation well-conditioned and prevents the scale from collapsing
    toward zero early in training.
    """

    def __init__(self, audio: AudioEncoder, text: TextEncoder,
                 init_temperature: float = 0.07, max_logit_scale: float = 100.0):
        super().__init__()
        self.audio = audio
        self.text = text
        import math

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))
        self.max_logit_scale = max_logit_scale

    def encode_audio(self, feats, lengths=None, normalize: bool = True):
        emb = self.audio(feats, lengths)
        return F.normalize(emb, dim=-1) if normalize else emb

    def encode_text(self, input_ids, attention_mask=None, normalize: bool = True):
        emb = self.text(input_ids, attention_mask)
        return F.normalize(emb, dim=-1) if normalize else emb

    def clamp_logit_scale(self):
        """Keep exp(logit_scale) bounded; call after each optimiser step."""
        import math

        with torch.no_grad():
            self.logit_scale.clamp_(max=math.log(self.max_logit_scale))

    def forward(self, batch: dict) -> dict:
        a = self.encode_audio(batch["audio_feats"], batch.get("audio_lengths"))
        t = self.encode_text(batch["input_ids"], batch.get("attention_mask"))
        scale = self.logit_scale.exp()
        logits = scale * a @ t.t()
        return {"audio_emb": a, "text_emb": t, "logits": logits, "scale": scale}
