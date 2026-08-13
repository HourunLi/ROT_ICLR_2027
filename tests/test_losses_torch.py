import pytest

torch = pytest.importorskip("torch")

from rot_extensions.losses import (
    ROTAlignmentLoss,
    chamfer_token_distance,
    hierarchical_preference_loss,
    maximum_mean_discrepancy,
    order_aware_sequence_similarity,
)


def test_sequence_similarity_detects_adjacent_swap():
    base = torch.eye(8).unsqueeze(0)
    swapped = base.clone()
    swapped[:, 3], swapped[:, 4] = swapped[:, 4].clone(), swapped[:, 3].clone()

    same = order_aware_sequence_similarity(base, base)
    disrupted = order_aware_sequence_similarity(base, swapped)

    assert disrupted.item() < same.item()


def test_hierarchical_preference_orders_mild_before_severe_negatives():
    anchor = torch.eye(8).unsqueeze(0)
    positive = anchor.clone()
    mild = anchor.clone()
    mild[:, 3], mild[:, 4] = mild[:, 4].clone(), mild[:, 3].clone()
    severe = torch.flip(anchor, dims=[1])
    negatives = torch.stack([mild, severe], dim=1)
    ranks = torch.tensor([[1.0, 3.0]])

    loss = hierarchical_preference_loss(
        anchor,
        positive,
        negatives,
        negative_ranks=ranks,
        order_margin=0.05,
        hierarchy_margin=0.05,
    )

    assert loss.item() < 0.1


def test_mmd_is_per_sample_not_batch_pooled():
    predicted = torch.tensor([[[0.0], [0.0]], [[10.0], [10.0]]])
    target = torch.tensor([[[10.0], [10.0]], [[0.0], [0.0]]])

    loss = maximum_mean_discrepancy(predicted, target, bandwidth=1.0)

    assert loss.item() > 0.5


def test_chamfer_is_smaller_for_matching_sets():
    x = torch.randn(2, 4, 8)
    near = x + 0.01 * torch.randn_like(x)
    far = x + 5.0

    assert chamfer_token_distance(x, near) < chamfer_token_distance(x, far)


def test_composite_loss_returns_corrected_metrics():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    negative = torch.flip(target, dims=[1])
    output = ROTAlignmentLoss()(
        predicted,
        target,
        negative_tokens=negative,
        rollout_tokens=predicted,
        rollout_target_tokens=target,
        step=100,
    )

    metrics = output.metrics()
    assert output.total.ndim == 0
    assert "loss/preference" in metrics
    assert "loss/set_alignment" in metrics
