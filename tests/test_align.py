import numpy as np
import pytest

from alignecho.align import (cosine_sim_matrix, dtw_align, segment_boundaries,
                             soft_alignment)


def test_cosine_sim_matrix_shape_and_range():
    rng = np.random.RandomState(0)
    a = rng.randn(7, 16)
    t = rng.randn(5, 16)
    sim = cosine_sim_matrix(a, t)
    assert sim.shape == (7, 5)
    assert sim.max() <= 1.0 + 1e-6
    assert sim.min() >= -1.0 - 1e-6


def test_dtw_identity_path_is_diagonal():
    # a perfectly diagonal similarity matrix should align frame i to token i
    n = 6
    sim = np.eye(n) * 0.9 + 0.05
    result = dtw_align(sim)
    assert result.path[0] == (0, 0)
    assert result.path[-1] == (n - 1, n - 1)
    mapping = result.to_frame_token_map()
    assert list(mapping) == list(range(n))


def test_dtw_monotonic_non_decreasing():
    rng = np.random.RandomState(3)
    sim = rng.rand(10, 8)
    result = dtw_align(sim)
    prev_i, prev_j = -1, -1
    for i, j in result.path:
        assert i >= prev_i
        assert j >= prev_j
        prev_i, prev_j = i, j


def test_dtw_endpoints_anchored_with_band():
    rng = np.random.RandomState(11)
    sim = rng.rand(12, 12)
    result = dtw_align(sim, band=4)
    assert result.path[0] == (0, 0)
    assert result.path[-1] == (11, 11)


def test_segment_boundaries_cover_full_duration():
    sim = np.eye(5)
    result = dtw_align(sim)
    spans = segment_boundaries(result, hop_seconds=0.01)
    assert spans[0][1] == 0.0
    assert spans[-1][2] == pytest.approx(5 * 0.01)


def test_soft_alignment_rows_sum_to_one():
    rng = np.random.RandomState(7)
    sim = rng.rand(4, 9)
    soft = soft_alignment(sim, temperature=0.2)
    assert np.allclose(soft.sum(axis=1), 1.0)


def test_dtw_rejects_empty():
    with pytest.raises(ValueError):
        dtw_align(np.zeros((0, 3)))
