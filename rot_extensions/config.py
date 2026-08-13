"""Configuration objects for RoT alignment experiments."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SelfForcingConfig:
    """Curriculum schedule for teacher-forced to self-forced rollout training."""

    warmup_steps: int = 1_000
    ramp_steps: int = 8_000
    start_weight: float = 0.0
    end_weight: float = 1.0
    distance_temperature: float = 0.25
    max_distance_weight: float = 2.0


@dataclass(frozen=True)
class ROTAlignmentConfig:
    """Loss weights for the RoT temporal/set-level alignment objective."""

    point_alignment_weight: float = 1.0
    triplet_weight: float = 0.5
    mmd_weight: float = 0.25
    self_forcing_weight: float = 0.0
    triplet_margin: float = 0.2
    mmd_bandwidth: float | None = None
    self_forcing: SelfForcingConfig = field(default_factory=SelfForcingConfig)
