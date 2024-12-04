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


def dtw_align(sim: np.ndarray, band: Optional[int] = None) -> AlignmentResult:
    """Dynamic-time-warping alignment over a similarity matrix.

    Parameters
    ----------
    sim:
        ``(T_a, T_t)`` cosine-similarity matrix. Higher == more similar.
    band:
        Optional Sakoe-Chiba band radius. When set, cells whose normalised
        diagonal offset exceeds ``band`` are forbidden, which both speeds up
        the search and discourages wildly non-monotonic warps.
    """
    if sim.ndim != 2:
        raise ValueError("sim must be a 2-D matrix")
    n, m = sim.shape
    if n == 0 or m == 0:
        raise ValueError("similarity matrix has a zero dimension")

    cost = 1.0 - sim  # convert similarity to a non-negative-ish cost
    inf = np.float64(np.inf)
    acc = np.full((n, m), inf, dtype=np.float64)
    # back-pointer stores the index into _STEPS used to reach each cell
    back = np.full((n, m), -1, dtype=np.int8)

    acc[0, 0] = cost[0, 0]
    # first column / row can only be reached by a single direction
    for i in range(1, n):
        acc[i, 0] = acc[i - 1, 0] + cost[i, 0]
        back[i, 0] = 1  # came from (i-1, 0)
    for j in range(1, m):
        acc[0, j] = acc[0, j - 1] + cost[0, j]
        back[0, j] = 2  # came from (0, j-1)

    ratio = m / float(n)
    for i in range(1, n):
        for j in range(1, m):
            if band is not None and abs(j - i * ratio) > band:
                continue
            best_k = -1
            best_val = inf
            for k, (di, dj) in enumerate(_STEPS):
                pi, pj = i - di, j - dj
                if pi < 0 or pj < 0:
                    continue
                val = acc[pi, pj]
                if val < best_val:
                    best_val = val
                    best_k = k
            if best_k >= 0:
                acc[i, j] = best_val + cost[i, j]
                back[i, j] = best_k

    path = _backtrace(back, n, m)
    return AlignmentResult(path=path, cost=float(acc[n - 1, m - 1]),
                           cost_matrix=acc, sim_matrix=sim)


def _backtrace(back: np.ndarray, n: int, m: int) -> List[Tuple[int, int]]:
    """Walk the back-pointer grid from the corner to the origin.

    Returns the path in forward (ascending) order. The loop terminates when it
    reaches ``(0, 0)``; boundary cells store an unambiguous single direction so
    we never step off the grid.
    """
    i, j = n - 1, m - 1
    path: List[Tuple[int, int]] = [(i, j)]
    while (i, j) != (0, 0):
        k = back[i, j]
        if k < 0:
            # unreachable corner (e.g. a too-narrow band); bail out gracefully
            break
        di, dj = _STEPS[k]
        i, j = i - di, j - dj
        path.append((i, j))
    path.reverse()
    return path


def segment_boundaries(result: AlignmentResult,
                       hop_seconds: float) -> List[Tuple[int, float, float]]:
    """Derive (token_index, start_sec, end_sec) spans from an alignment.

    ``hop_seconds`` is the audio frame hop in seconds (e.g. 0.01 for a 10 ms
    hop). Tokens that the path never dwells on collapse to zero-length spans,
    which downstream code can choose to drop.
    """
    mapping = result.to_frame_token_map()
    spans: List[Tuple[int, float, float]] = []
    if mapping.size == 0:
        return spans
    cur_tok = int(mapping[0])
    start = 0
    for frame in range(1, mapping.size):
        if int(mapping[frame]) != cur_tok:
            spans.append((cur_tok, start * hop_seconds, frame * hop_seconds))
            cur_tok = int(mapping[frame])
            start = frame
    spans.append((cur_tok, start * hop_seconds, mapping.size * hop_seconds))
    return spans


def soft_alignment(sim: np.ndarray, temperature: float = 0.1) -> np.ndarray:
    """A differentiable-style soft alignment via row-wise softmax.

    Not used by the hard DTW path but handy as an attention-like visualisation
    or as a cheap alternative when a strict monotonic path is not required.
    """
    z = sim / max(temperature, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
