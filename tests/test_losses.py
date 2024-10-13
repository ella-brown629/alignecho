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


