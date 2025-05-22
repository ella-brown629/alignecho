import torch

from alignecho.losses import (HybridContrastiveLoss, InfoNCELoss,
                              TripletMarginLoss, alignment_accuracy, info_nce)


def _matched_logits(n=8, scale=10.0):
    # logits whose diagonal dominates -> the "easy" matched case
    return torch.eye(n) * scale


def test_info_nce_zero_when_diagonal_dominates():
    logits = _matched_logits(scale=50.0)
    loss = info_nce(logits)
    assert loss.item() < 1e-3


def test_info_nce_higher_for_random():
    torch.manual_seed(0)
    rand = torch.randn(8, 8)
    matched = _matched_logits(scale=20.0)
    assert info_nce(rand).item() > info_nce(matched).item()


def test_info_nce_module_matches_functional():
    torch.manual_seed(1)
    logits = torch.randn(6, 6)
    mod = InfoNCELoss()
    assert torch.allclose(mod(logits), info_nce(logits))


def test_triplet_nonnegative():
    torch.manual_seed(2)
    a = torch.randn(5, 16)
    t = torch.randn(5, 16)
    loss = TripletMarginLoss(margin=0.2)(a, t)
    assert loss.item() >= 0.0


def test_hybrid_reduces_to_infonce_at_alpha_one():
    torch.manual_seed(3)
    a = torch.randn(7, 16)
    t = torch.randn(7, 16)
    logits = a @ t.t()
    hybrid = HybridContrastiveLoss(alpha=1.0)
    assert torch.allclose(hybrid(logits, a, t), info_nce(logits))


def test_alignment_accuracy_perfect():
    logits = _matched_logits(scale=30.0)
    acc = alignment_accuracy(logits)
    assert acc.item() == 1.0


def test_hybrid_alpha_validation():
    import pytest

    with pytest.raises(ValueError):
        HybridContrastiveLoss(alpha=1.5)
