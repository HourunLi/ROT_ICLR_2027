import pytest

torch = pytest.importorskip("torch")

from rot_extensions.losses import (
    ROTAlignmentConfig,
    ROTAlignmentLoss,
    chamfer_token_distance,
    content_set_alignment_loss,
    estimate_order_margin_ceiling,
    hierarchical_preference_loss,
    maximum_mean_discrepancy,
    order_aware_sequence_similarity,
    rollout_holistic_alignment_loss,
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


def test_hierarchical_preference_requires_ranks_for_multiple_negatives():
    anchor = torch.eye(4).unsqueeze(0)
    positive = anchor.clone()
    negatives = torch.stack([positive.roll(1, dims=1), torch.flip(positive, dims=[1])], dim=1)

    with pytest.raises(ValueError, match="negative_ranks"):
        hierarchical_preference_loss(anchor, positive, negatives)


def test_hierarchical_preference_allows_explicit_flat_ablation():
    anchor = torch.eye(4).unsqueeze(0)
    positive = anchor.clone()
    negatives = torch.stack([positive.roll(1, dims=1), torch.flip(positive, dims=[1])], dim=1)

    loss = hierarchical_preference_loss(
        anchor,
        positive,
        negatives,
        require_negative_ranks=False,
    )

    assert loss.ndim == 0


def test_hierarchical_preference_rejects_flat_ranks_in_strict_mode():
    anchor = torch.eye(4).unsqueeze(0)
    positive = anchor.clone()
    negatives = torch.stack([positive.roll(1, dims=1), torch.flip(positive, dims=[1])], dim=1)
    ranks = torch.tensor([[1.0, 1.0]])

    with pytest.raises(ValueError, match="severity levels"):
        hierarchical_preference_loss(anchor, positive, negatives, negative_ranks=ranks)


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


def test_composite_loss_requires_content_views_when_set_alignment_enabled():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    with pytest.raises(ValueError, match="content-only"):
        loss_fn(predicted, target)


def test_composite_loss_accepts_explicit_content_views():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    content_target = torch.randn(2, 4, 3)
    content_predicted = content_target + 0.05 * torch.randn_like(content_target)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    output = loss_fn(
        predicted,
        target,
        set_predicted_tokens=content_predicted,
        set_target_tokens=content_target,
    )

    assert output.set_alignment.item() > 0.0


def test_composite_loss_rejects_clone_as_content_view():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    with pytest.raises(ValueError, match="numerically identical"):
        loss_fn(
            predicted,
            target,
            set_predicted_tokens=predicted.detach(),
            set_target_tokens=target.clone(),
        )


def test_composite_loss_rejects_mean_centered_content_view():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    content_target = target - target.mean(dim=1, keepdim=True)
    content_predicted = predicted - predicted.mean(dim=1, keepdim=True)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    with pytest.raises(ValueError, match="affine"):
        loss_fn(
            predicted,
            target,
            set_predicted_tokens=content_predicted,
            set_target_tokens=content_target,
        )


def test_composite_loss_rejects_rescaled_content_view():
    """A uniform rescale is still a per-token invertible affine map, so it
    leaks exactly as much order information as the raw stream despite not
    being caught by a pure additive-offset check."""

    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    with pytest.raises(ValueError, match="affine"):
        loss_fn(
            predicted,
            target,
            set_predicted_tokens=predicted * 2.7,
            set_target_tokens=target * 2.7,
        )


def test_composite_loss_rejects_combined_affine_content_view():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    with pytest.raises(ValueError, match="affine"):
        loss_fn(
            predicted,
            target,
            set_predicted_tokens=predicted * -0.5 + 3.0,
            set_target_tokens=target * -0.5 + 3.0,
        )


def test_affine_leakage_check_does_not_flag_independent_same_shape_view():
    """A genuinely independent, same-shape view must not be rejected -- the
    affine check should only fire on views reconstructible from the ordered
    stream, not on every same-shape tensor."""

    target = torch.randn(2, 8, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    independent_content = torch.randn(2, 8, 8)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    output = loss_fn(
        predicted,
        target,
        set_predicted_tokens=independent_content,
        set_target_tokens=independent_content + 0.05 * torch.randn_like(independent_content),
    )

    assert output.set_alignment.item() >= 0.0


def test_affine_leakage_check_skips_too_few_tokens_to_avoid_false_positives():
    """With fewer than 4 tokens, a 2-parameter affine fit is trivially exact
    for any pair of same-shape tensors, so the check must not run (it would
    otherwise reject legitimate content views by coincidence)."""

    target = torch.randn(2, 2, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    independent_content = torch.randn(2, 2, 8)
    loss_fn = ROTAlignmentLoss(ROTAlignmentConfig(set_alignment_weight=0.25))

    output = loss_fn(
        predicted,
        target,
        set_predicted_tokens=independent_content,
        set_target_tokens=independent_content + 0.05 * torch.randn_like(independent_content),
    )

    assert output.set_alignment.item() >= 0.0


def test_composite_loss_builds_negative_ranks_from_metadata():
    target = torch.eye(4).unsqueeze(0)
    predicted = target + 0.01 * torch.randn_like(target)
    mild = target.roll(1, dims=1)
    severe = torch.flip(target, dims=[1])
    negatives = torch.stack([mild, severe], dim=1)
    metadata = [[{"preference_rank": 1}, {"preference_rank": 3}]]

    output = ROTAlignmentLoss()(
        predicted,
        target,
        negative_tokens=negatives,
        negative_metadata=metadata,
    )

    assert output.preference.ndim == 0


def test_composite_loss_rejects_multi_negative_without_ranks():
    target = torch.randn(2, 4, 8)
    predicted = target + 0.05 * torch.randn_like(target)
    negatives = torch.stack([target.roll(1, dims=1), torch.flip(target, dims=[1])], dim=1)

    with pytest.raises(ValueError, match="negative_ranks"):
        ROTAlignmentLoss()(predicted, target, negative_tokens=negatives)


def test_content_set_alignment_is_permutation_invariant_by_design():
    x = torch.randn(2, 4, 8)
    reversed_x = torch.flip(x, dims=[1])

    assert content_set_alignment_loss(x, reversed_x).item() == pytest.approx(0.0, abs=1e-6)


def test_rollout_alignment_detaches_target():
    rollout = torch.randn(2, 4, 8, requires_grad=True)
    target = torch.randn(2, 4, 8, requires_grad=True)

    loss = rollout_holistic_alignment_loss(rollout, target, detach_target=True)
    loss.backward()

    assert rollout.grad is not None
    assert target.grad is None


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


def test_maximum_mean_discrepancy_matches_reference_per_sample_loop():
    """Regression test for the batched-cdist rewrite: it must reproduce the
    original per-sample Python-loop computation exactly, including gradients.

    The reference kernel/bandwidth logic is reimplemented here deliberately,
    rather than imported, so this test still catches a regression even if
    `maximum_mean_discrepancy` and its private helpers are edited together.
    """

    from rot_extensions.losses import _sample_bandwidth

    def reference_rbf_kernel(x, y, gamma):
        distance = torch.cdist(x, y, p=2).pow(2)
        return torch.exp(-gamma * distance)

    def reference_mmd(predicted_tokens, target_tokens, *, bandwidth=None):
        losses = []
        for predicted, target in zip(predicted_tokens, target_tokens):
            sample_bandwidth = _sample_bandwidth(predicted, target, bandwidth)
            gamma = 1.0 / (2.0 * max(sample_bandwidth, 1e-6))
            xx = reference_rbf_kernel(predicted, predicted, gamma)
            yy = reference_rbf_kernel(target, target, gamma)
            xy = reference_rbf_kernel(predicted, target, gamma)
            losses.append(xx.mean() + yy.mean() - 2.0 * xy.mean())
        return torch.stack(losses).mean()

    torch.manual_seed(0)
    predicted = torch.randn(3, 6, 5, requires_grad=True)
    target = torch.randn(3, 6, 5, requires_grad=True)
    predicted_ref = predicted.detach().clone().requires_grad_()
    target_ref = target.detach().clone().requires_grad_()

    vectorized = maximum_mean_discrepancy(predicted, target)
    reference = reference_mmd(predicted_ref, target_ref)
    assert vectorized.item() == pytest.approx(reference.item(), abs=1e-6)

    vectorized.backward()
    reference.backward()
    assert torch.allclose(predicted.grad, predicted_ref.grad, atol=1e-6)
    assert torch.allclose(target.grad, target_ref.grad, atol=1e-6)

    vectorized_fixed_bw = maximum_mean_discrepancy(predicted.detach(), target.detach(), bandwidth=2.5)
    reference_fixed_bw = reference_mmd(predicted.detach(), target.detach(), bandwidth=2.5)
    assert vectorized_fixed_bw.item() == pytest.approx(reference_fixed_bw.item(), abs=1e-6)


def test_order_margin_ceiling_shrinks_with_more_tokens():
    """Quantifies the O(1/tokens) dilution documented on
    `hierarchical_preference_loss`: a single adjacent swap perturbs a fixed
    number of positions, so its detectability shrinks as sequences lengthen."""

    torch.manual_seed(0)
    short_ceiling = estimate_order_margin_ceiling(8, trials=128)
    long_ceiling = estimate_order_margin_ceiling(64, trials=128)

    assert long_ceiling < short_ceiling / 2


def test_order_margin_ceiling_flags_default_margin_as_unreachable_at_rot_scale():
    """At RoT's real latent-token counts (32-64, per the RoT paper's ablation
    table), the library default `order_margin=0.2` is not achievable for the
    mildest (adjacent-swap) negative even with a perfectly trained model."""

    torch.manual_seed(0)
    default_config = ROTAlignmentConfig()

    for tokens in (32, 64):
        ceiling = estimate_order_margin_ceiling(tokens, trials=192)
        assert ceiling < default_config.order_margin


def test_order_margin_ceiling_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="tokens"):
        estimate_order_margin_ceiling(1)
    with pytest.raises(ValueError, match="corruption"):
        estimate_order_margin_ceiling(8, corruption="segment_mismatch")
