"""alignecho -- cross-modal audio-text alignment & retrieval toolkit."""

__version__ = "0.2.0"

from .align import (AlignmentResult, cosine_sim_matrix, dtw_align,
                    segment_boundaries, soft_alignment)

__all__ = [
    "__version__",
    "cosine_sim_matrix",
    "dtw_align",
    "AlignmentResult",
    "segment_boundaries",
    "soft_alignment",
]
