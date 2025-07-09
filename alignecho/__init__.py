"""alignecho -- cross-modal audio-text alignment & retrieval toolkit.

Public surface is intentionally small. The numpy-only utilities (``align`` and
``retrieval``) import cleanly without torch/transformers, while the encoder and
training pieces are imported lazily on first use to keep ``import alignecho``
fast and dependency-light.
"""

from __future__ import annotations

__version__ = "0.6.0"

from .align import (AlignmentResult, cosine_sim_matrix, dtw_align,
                    segment_boundaries, soft_alignment)
from .retrieval import (RetrievalReport, aggregate_reports,
                        evaluate_bidirectional, evaluate_direction,
                        mean_rank, median_rank, ranks_of_matches, recall_at_k)

__all__ = [
    "__version__",
    # alignment
    "cosine_sim_matrix",
    "dtw_align",
    "AlignmentResult",
    "segment_boundaries",
    "soft_alignment",
    # retrieval
    "ranks_of_matches",
    "recall_at_k",
    "median_rank",
    "mean_rank",
    "evaluate_direction",
    "evaluate_bidirectional",
    "aggregate_reports",
    "RetrievalReport",
]


def __getattr__(name):  # pragma: no cover - thin lazy re-export shim
    """Lazily expose the heavy (torch-dependent) symbols on attribute access."""
    if name in {"AudioEncoder", "TextEncoder", "AlignEchoModel"}:
        from . import encoders

        return getattr(encoders, name)
    if name in {"InfoNCELoss", "info_nce", "HybridContrastiveLoss"}:
        from . import losses

        return getattr(losses, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
