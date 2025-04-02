"""Mini-benchmark runner: encode a manifest, score retrieval, write a report.

This ties the pieces together end to end: load a checkpoint (or a fresh model
for smoke tests), embed every audio-text pair listed in an eval manifest, then
compute bidirectional retrieval metrics and dump a tidy pandas table plus a
JSON summary. Designed to be the thing you point at a held-out split.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import AudioTextDataset, build_collate
from .encoders import (AlignEchoModel, AudioEncoder, AudioEncoderConfig,
                       TextEncoder, TextEncoderConfig)
from .retrieval import aggregate_reports, evaluate_bidirectional

try:
    import pandas as pd

    _HAS_PANDAS = True
except Exception:  # pragma: no cover
    pd = None
    _HAS_PANDAS = False


def load_model(checkpoint: Optional[str],
               audio_cfg: Optional[AudioEncoderConfig] = None,
               text_cfg: Optional[TextEncoderConfig] = None) -> AlignEchoModel:
    """Reconstruct an :class:`AlignEchoModel` and optionally load weights."""
    audio = AudioEncoder(audio_cfg or AudioEncoderConfig())
    text = TextEncoder(text_cfg or TextEncoderConfig())
    model = AlignEchoModel(audio, text)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state["model"])
    model.eval()
    return model


@torch.no_grad()
def embed_manifest(model: AlignEchoModel, manifest: str,
                   model_name: str = "distilbert-base-uncased",
                   batch_size: int = 32, device: str = "cpu") -> Dict[str, np.ndarray]:
    """Return stacked audio/text embeddings and uids for a whole manifest."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available())
                       else "cpu")
    model = model.to(dev)
    collate = build_collate(model_name)
    ds = AudioTextDataset(manifest)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                        collate_fn=collate)
    a_chunks, t_chunks, uids = [], [], []
    for batch in loader:
        feats = batch["audio_feats"].to(dev)
        lengths = batch["audio_lengths"].to(dev)
        ids = batch["input_ids"].to(dev)
        mask = batch["attention_mask"].to(dev)
        a = model.encode_audio(feats, lengths).cpu().numpy()
        t = model.encode_text(ids, mask).cpu().numpy()
        a_chunks.append(a)
        t_chunks.append(t)
        uids.extend(batch["uids"])
    return {
        "audio": np.concatenate(a_chunks, axis=0),
        "text": np.concatenate(t_chunks, axis=0),
        "uids": np.array(uids),
    }


