"""Cross-modal retrieval metrics: Recall@k, median rank and mean rank.

Given a square (or rectangular) cross-modal similarity matrix where row ``i``
and column ``i`` form a ground-truth pair, we rank every gallery item per query
and summarise how highly the true match is ranked. All functions are numpy and
operate on the full matrix at once -- no Python-level per-query loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


def ranks_of_matches(sim: np.ndarray,
                     gt: Optional[np.ndarray] = None) -> np.ndarray:
    """Return the 1-based rank of the ground-truth match for each query row.

    ``sim`` is ``(N_query, N_gallery)`` with higher == better. By default the
    ground-truth gallery index for query ``i`` is ``i`` (the aligned diagonal).
    Pass ``gt`` to supply an explicit mapping when the gallery is reordered.
    """
    n = sim.shape[0]
    if gt is None:
        gt = np.arange(n)
    # argsort descending: for each row, gallery indices from best to worst.
    order = np.argsort(-sim, axis=1, kind="stable")
    # position of the true index within the sorted order, per row
    # (vectorised: build a rank lookup with argsort-of-argsort)
    inv = np.argsort(order, axis=1, kind="stable")  # inv[i, g] = rank of g
    ranks = inv[np.arange(n), gt] + 1  # +1 for 1-based ranks
    return ranks.astype(np.int64)


def recall_at_k(ranks: np.ndarray, k: int) -> float:
    """Fraction of queries whose true match falls within the top ``k``."""
    if k <= 0:
        raise ValueError("k must be positive")
    return float((ranks <= k).mean())


def median_rank(ranks: np.ndarray) -> float:
    return float(np.median(ranks))


def mean_rank(ranks: np.ndarray) -> float:
    return float(np.mean(ranks))


def mean_reciprocal_rank(ranks: np.ndarray) -> float:
    return float(np.mean(1.0 / ranks))


@dataclass
class RetrievalReport:
    direction: str
    n_queries: int
    recall: Dict[int, float]
    medr: float
    meanr: float
    mrr: float

    def as_row(self) -> Dict[str, float]:
        row: Dict[str, float] = {"direction": self.direction,
                                 "n": self.n_queries}
        for k, v in self.recall.items():
            row[f"R@{k}"] = round(100.0 * v, 2)
        row["MedR"] = self.medr
        row["MeanR"] = round(self.meanr, 2)
        row["MRR"] = round(self.mrr, 4)
        return row


def evaluate_direction(sim: np.ndarray,
                       ks: Sequence[int] = (1, 5, 10),
                       direction: str = "a2t",
                       gt: Optional[np.ndarray] = None) -> RetrievalReport:
    """Compute the full metric bundle for one retrieval direction."""
    ranks = ranks_of_matches(sim, gt)
    recall = {k: recall_at_k(ranks, k) for k in ks}
    return RetrievalReport(
        direction=direction,
        n_queries=int(sim.shape[0]),
        recall=recall,
        medr=median_rank(ranks),
        meanr=mean_rank(ranks),
        mrr=mean_reciprocal_rank(ranks),
    )


def evaluate_bidirectional(audio_emb: np.ndarray,
                           text_emb: np.ndarray,
                           ks: Sequence[int] = (1, 5, 10),
                           normalize: bool = True) -> List[RetrievalReport]:
    """Evaluate both audio->text and text->audio retrieval.

    Embeddings are ``(N, D)``; row ``i`` of each is a positive pair. Returns a
    list with the a2t report first, then t2a.
    """
    if normalize:
        audio_emb = _l2(audio_emb)
        text_emb = _l2(text_emb)
    sim = audio_emb @ text_emb.T
    a2t = evaluate_direction(sim, ks, direction="a2t")
    t2a = evaluate_direction(sim.T, ks, direction="t2a")
    return [a2t, t2a]


def _l2(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def aggregate_reports(reports: Iterable[RetrievalReport],
                      ks: Sequence[int] = (1, 5, 10)) -> Dict[str, float]:
    """Average R@k / MedR across the supplied directions (the 'rsum' summary).

    ``rsum`` -- the sum of all recall values across both directions -- is a
    common single-number score for ranking checkpoints, so we include it too.
    """
    reports = list(reports)
    out: Dict[str, float] = {}
    for k in ks:
        vals = [r.recall[k] for r in reports]
        out[f"R@{k}_mean"] = round(100.0 * float(np.mean(vals)), 2)
    out["MedR_mean"] = float(np.mean([r.medr for r in reports]))
    out["rsum"] = round(sum(100.0 * v for r in reports for v in r.recall.values()), 2)
    return out
