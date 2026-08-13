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
    if generated_tokens.is_floating_point() or target_tokens.is_floating_point():
        raise TypeError(
            "`binary_token_drift` expects discrete token-id tensors, not continuous embeddings"
        )
    if generated_tokens.dim() > 2:
        raise ValueError(
            "`binary_token_drift` expects `[tokens]` or `[batch, tokens]` token ids, "
            f"got shape {tuple(generated_tokens.shape)}"
        )
    return (generated_tokens != target_tokens).to(torch.float32)


def compute_token_distance_weights(*_: object, **__: object) -> "torch.Tensor":
    """Removed compatibility shim for the unsafe distance-weight API."""

    raise RuntimeError(
        "`compute_token_distance_weights` was removed because it silently turned "
        "continuous RoT embeddings into scheduled-sampling-style weights. Use "
        "`binary_token_drift` only for discrete token-id diagnostics."
    )


# Backward-compatible aliases. New code should use RolloutAlignmentScheduler and
# should not treat this module as an implementation of the Self-Forcing paper's
# DMD/SiD/GAN training objective.
SelfForcingScheduler = RolloutAlignmentScheduler
