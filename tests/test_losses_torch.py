import pytest

torch = pytest.importorskip("torch")

from rot_extensions.losses import ROTAlignmentLoss, maximum_mean_discrepancy, triplet_order_loss


def test_triplet_order_loss_detects_reversed_sequence():
    base = torch.eye(4).unsqueeze(0)
    anchor = base.clone()
    positive = base + 0.01 * torch.randn_like(base)
    negative = torch.flip(base, dims=[1])

    loss = triplet_order_loss(anchor, positive, negative, margin=0.2)

    assert loss.item() < 0.2


def test_mmd_is_smaller_for_matching_sets():
    x = torch.randn(2, 4, 8)
    near = x + 0.01 * torch.randn_like(x)
    far = x + 5.0

    assert maximum_mean_discrepancy(x, near) < maximum_mean_discrepancy(x, far)


def test_composite_loss_returns_metrics():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    negative = torch.flip(target, dims=[1])
    output = ROTAlignmentLoss()(
        predicted,
        target,
        negative_tokens=negative,
        self_forced_tokens=predicted,
        teacher_forced_tokens=target,
        step=100,
    )

    metrics = output.metrics()
    assert output.total.ndim == 0
    assert "loss/triplet" in metrics
