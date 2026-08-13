import pytest

torch = pytest.importorskip("torch")

from rot_extensions import (
    RolloutAlignmentConfig,
    RolloutAlignmentScheduler,
    binary_token_drift,
)
from rot_extensions.self_forcing import compute_token_distance_weights


def test_rollout_alignment_scheduler_warms_up_and_ramps():
    scheduler = RolloutAlignmentScheduler(
        RolloutAlignmentConfig(
            warmup_steps=10,
            ramp_steps=10,
            start_weight=0.0,
            end_weight=1.0,
        )
    )

    assert scheduler.weight(0) == 0.0
    assert scheduler.weight(10) == 0.0
    assert 0.0 < scheduler.weight(15) < 1.0
    assert scheduler.weight(20) == 1.0
    assert scheduler.weight(100) == 1.0


def test_binary_token_drift_is_discrete_only():
    generated = torch.tensor([[1, 2, 3], [4, 5, 6]])
    target = torch.tensor([[1, 0, 3], [0, 5, 7]])

    drift = binary_token_drift(generated, target)

    assert drift.tolist() == [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]


def test_binary_token_drift_rejects_continuous_embeddings():
    generated = torch.randn(2, 4, 8)
    target = generated + 0.001 * torch.randn_like(generated)

    with pytest.raises(TypeError, match="discrete"):
        binary_token_drift(generated, target)


def test_removed_distance_weight_alias_fails_loudly():
    generated = torch.randn(2, 4, 8)
    target = generated + 0.001 * torch.randn_like(generated)

    with pytest.raises(RuntimeError, match="removed"):
        compute_token_distance_weights(generated, target, temperature=0.25, max_weight=2.0)
