"""Forced-alignment demo over a synthetic similarity matrix.

Run with: ``python examples/align_demo.py``

This needs only numpy. It fabricates per-frame audio embeddings and per-token
text embeddings that share a latent trajectory, builds the cosine-similarity
matrix, and recovers a monotonic alignment with DTW -- then prints the implied
token time spans.
"""

import numpy as np

from alignecho.align import (cosine_sim_matrix, dtw_align, segment_boundaries)


def make_synthetic_pair(n_frames=60, n_tokens=8, dim=32, seed=0):
    """Frames slowly traverse a sequence of token 'anchor' vectors."""
    rng = np.random.RandomState(seed)
    anchors = rng.randn(n_tokens, dim)
    # assign each frame to a token via a (slightly noisy) monotone schedule
    boundaries = np.linspace(0, n_frames, n_tokens + 1).astype(int)
    frames = np.zeros((n_frames, dim))
    for tok in range(n_tokens):
        lo, hi = boundaries[tok], boundaries[tok + 1]
        frames[lo:hi] = anchors[tok] + 0.15 * rng.randn(hi - lo, dim)
    return frames, anchors


def main():
    frames, tokens = make_synthetic_pair()
    sim = cosine_sim_matrix(frames, tokens)
    result = dtw_align(sim, band=12)
    print(f"alignment cost: {result.cost:.3f}")

    spans = segment_boundaries(result, hop_seconds=0.02)
    print("recovered token spans (10 ms hop x2 subsample assumed):")
    for tok, start, end in spans:
        print(f"  token {tok:>2d}: {start:6.3f}s -> {end:6.3f}s")


if __name__ == "__main__":
    main()
