"""Configuration objects for RoT alignment experiments."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RolloutAlignmentConfig:
    """Curriculum schedule for holistic rollout-level alignment."""

    warmup_steps: int = 1_000
    ramp_steps: int = 8_000
    start_weight: float = 0.0
    end_weight: float = 1.0
    loss_type: str = "chamfer"
    detach_target: bool = True


@dataclass(frozen=True)
class ROTAlignmentConfig:
    """Loss weights for the RoT temporal/set-level alignment objective."""

    point_alignment_weight: float = 1.0
    preference_weight: float = 0.5
    set_alignment_weight: float = 0.0
    rollout_alignment_weight: float = 0.0
    order_margin: float = 0.2
    hierarchy_margin: float = 0.1
    preference_transition_weight: float = 0.5
    set_alignment_type: str = "chamfer"
    mmd_bandwidth: float | None = None
    require_negative_ranks: bool = True
    require_set_content_views: bool = True
    rollout: RolloutAlignmentConfig = field(default_factory=RolloutAlignmentConfig)


# Backward-compatible alias for older experiment configs. New code should use
# RolloutAlignmentConfig because this is not the Self-Forcing paper's exact DMD
# objective.
SelfForcingConfig = RolloutAlignmentConfig
