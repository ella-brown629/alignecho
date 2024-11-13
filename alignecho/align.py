"""Monotonic forced-alignment over a cross-modal similarity matrix via DTW.

Given per-frame audio embeddings and per-token text embeddings we build a
cosine-similarity matrix ``S`` of shape ``(T_audio, T_text)`` and find the
lowest-cost monotonic path through ``cost = 1 - S`` using dynamic time warping.
The resulting path is a forced alignment between audio frames and text tokens,
useful for visualising what the model attends to and for deriving rough token
time-stamps.

Everything here is pure numpy so it can run without a GPU or torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

# Step moves allowed by the classic DTW recurrence. Each tuple is
# (delta_i, delta_j): diagonal (match), insertion (skip text), deletion (skip
# audio). The diagonal is preferred on ties because it yields the most
# balanced alignment.
_STEPS: Tuple[Tuple[int, int], ...] = ((1, 1), (1, 0), (0, 1))


def cosine_sim_matrix(audio: np.ndarray, text: np.ndarray,
                      eps: float = 1e-8) -> np.ndarray:
    """Cosine similarity between every audio frame and text token.

    ``audio`` is ``(T_a, D)`` and ``text`` is ``(T_t, D)``; returns
    ``(T_a, T_t)`` with values in ``[-1, 1]``.
    """
    a = audio / (np.linalg.norm(audio, axis=1, keepdims=True) + eps)
    t = text / (np.linalg.norm(text, axis=1, keepdims=True) + eps)
    return a @ t.T


@dataclass
class AlignmentResult:
    path: List[Tuple[int, int]]
    cost: float
    cost_matrix: np.ndarray = field(repr=False)
    sim_matrix: np.ndarray = field(repr=False)

    def to_frame_token_map(self) -> np.ndarray:
        """Collapse the path to one assigned token index per audio frame.

        When a frame maps to multiple tokens (a horizontal run) we keep the
        last token on the path for that frame, which corresponds to the most
        advanced token the alignment has reached.
        """
        n_frames = self.sim_matrix.shape[0]
        mapping = np.full(n_frames, -1, dtype=np.int64)
        for i, j in self.path:
            mapping[i] = j
        # forward-fill any frame that never appeared (shouldn't happen for a
        # complete path, but guards against degenerate inputs)
        last = 0
        for i in range(n_frames):
            if mapping[i] < 0:
                mapping[i] = last
            else:
                last = mapping[i]
        return mapping


