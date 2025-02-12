import numpy as np
import pytest

from alignecho.retrieval import (aggregate_reports, evaluate_bidirectional,
                                 evaluate_direction, mean_reciprocal_rank,
                                 ranks_of_matches, recall_at_k)


def test_perfect_retrieval_ranks_all_one():
    sim = np.eye(8)
    ranks = ranks_of_matches(sim)
    assert (ranks == 1).all()
    assert recall_at_k(ranks, 1) == 1.0


def test_worst_case_diagonal_is_last():
    n = 5
    # make the diagonal the smallest entry in every row
    sim = np.ones((n, n))
    np.fill_diagonal(sim, -1.0)
    ranks = ranks_of_matches(sim)
    assert (ranks == n).all()
    assert recall_at_k(ranks, 1) == 0.0
    assert recall_at_k(ranks, n) == 1.0


def test_recall_monotonic_in_k():
    rng = np.random.RandomState(1)
    sim = rng.rand(20, 20)
    ranks = ranks_of_matches(sim)
    r1 = recall_at_k(ranks, 1)
    r5 = recall_at_k(ranks, 5)
    r10 = recall_at_k(ranks, 10)
    assert r1 <= r5 <= r10


def test_mrr_bounds():
    rng = np.random.RandomState(2)
    sim = rng.rand(15, 15)
    ranks = ranks_of_matches(sim)
    mrr = mean_reciprocal_rank(ranks)
    assert 0.0 < mrr <= 1.0


def test_evaluate_direction_report_fields():
    sim = np.eye(10)
    rep = evaluate_direction(sim, ks=(1, 5), direction="a2t")
    assert rep.direction == "a2t"
    assert rep.n_queries == 10
    assert rep.recall[1] == 1.0
    row = rep.as_row()
    assert row["R@1"] == 100.0


def test_bidirectional_and_aggregate():
    rng = np.random.RandomState(5)
    emb = rng.randn(12, 32)
    # identical embeddings for both towers -> perfect retrieval both ways
    reports = evaluate_bidirectional(emb, emb.copy(), ks=(1, 5, 10))
    assert len(reports) == 2
    agg = aggregate_reports(reports, ks=(1, 5, 10))
    assert agg["R@1_mean"] == 100.0
    assert agg["rsum"] == pytest.approx(600.0)


def test_recall_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        recall_at_k(np.array([1, 2, 3]), 0)
