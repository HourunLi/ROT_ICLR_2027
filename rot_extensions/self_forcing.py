"""Rollout-level curriculum helpers for autoregressive RoT tokens."""

from __future__ import annotations

import math

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - lets docs import without torch.
    torch = None

from .config import RolloutAlignmentConfig


class RolloutAlignmentScheduler:
    """Smoothly increases holistic rollout-alignment pressure during training."""

    def __init__(self, config: RolloutAlignmentConfig | None = None) -> None:
        self.config = config or RolloutAlignmentConfig()

    def weight(self, step: int) -> float:
        """Return the global rollout-alignment loss multiplier for a train step."""

        cfg = self.config
        if step < cfg.warmup_steps:
            return cfg.start_weight
        if cfg.ramp_steps <= 0:
            return cfg.end_weight

        progress = min(1.0, max(0.0, (step - cfg.warmup_steps) / cfg.ramp_steps))
        smooth_progress = 0.5 - 0.5 * math.cos(math.pi * progress)
        return cfg.start_weight + (cfg.end_weight - cfg.start_weight) * smooth_progress


def binary_token_drift(
    generated_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *_: object,
    **__: object,
) -> "torch.Tensor":
    """Return token mismatch indicators for discrete ids.

    This helper is kept for diagnostics only. It is intentionally not used as a
    loss weight because distance-weighted index-wise correction would turn the
    rollout term back into scheduled sampling / teacher-forcing pressure.
    """

    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for token drift diagnostics")

    if generated_tokens.shape != target_tokens.shape:
        raise ValueError(
            "`generated_tokens` and `target_tokens` must have the same shape, "
            f"got {tuple(generated_tokens.shape)} and {tuple(target_tokens.shape)}"
        )
    return (generated_tokens != target_tokens).to(torch.float32)


# Backward-compatible aliases. New code should use RolloutAlignmentScheduler and
# should not treat this module as an implementation of the Self-Forcing paper's
# DMD/SiD/GAN training objective.
SelfForcingScheduler = RolloutAlignmentScheduler
compute_token_distance_weights = binary_token_drift
