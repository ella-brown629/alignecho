"""Retrieval-metrics demo on random embeddings vs. a planted-signal case.

Run with: ``python examples/retrieval_demo.py``

Shows how Recall@k / MedR respond as the two towers go from uncorrelated to
sharing a common signal -- a quick sanity check that the metrics behave.
"""

import numpy as np

from alignecho.retrieval import aggregate_reports, evaluate_bidirectional


def planted(n=200, dim=64, signal=0.0, seed=0):
    rng = np.random.RandomState(seed)
    shared = rng.randn(n, dim)
    audio = signal * shared + (1 - signal) * rng.randn(n, dim)
    text = signal * shared + (1 - signal) * rng.randn(n, dim)
    return audio, text


def main():
    for s in (0.0, 0.3, 0.6, 0.9):
        a, t = planted(signal=s)
        reports = evaluate_bidirectional(a, t, ks=(1, 5, 10))
        agg = aggregate_reports(reports, ks=(1, 5, 10))
        print(f"signal={s:.1f}  R@1={agg['R@1_mean']:5.1f}  "
              f"R@5={agg['R@5_mean']:5.1f}  R@10={agg['R@10_mean']:5.1f}  "
              f"MedR={agg['MedR_mean']:.1f}  rsum={agg['rsum']:.1f}")


if __name__ == "__main__":
    main()
