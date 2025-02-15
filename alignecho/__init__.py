"""alignecho -- cross-modal audio-text alignment & retrieval toolkit."""

__version__ = "0.3.0"

from .align import cosine_sim_matrix, dtw_align, segment_boundaries
from .retrieval import (evaluate_bidirectional, ranks_of_matches, recall_at_k,
                        median_rank, mean_rank)

__all__ = [
    "__version__",
    "cosine_sim_matrix",
    "dtw_align",
    "segment_boundaries",
    "ranks_of_matches",
    "recall_at_k",
    "median_rank",
    "mean_rank",
    "evaluate_bidirectional",
]
