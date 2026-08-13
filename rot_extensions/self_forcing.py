"""Teacher-forcing to self-forcing schedules for autoregressive RoT tokens."""

from __future__ import annotations

import math

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - lets docs import without torch.
    torch = None
    F = None

from .config import SelfForcingConfig


class SelfForcingScheduler:
    """Smoothly increases self-forced rollout pressure during training."""

    def __init__(self, config: SelfForcingConfig | None = None) -> None:
        self.config = config or SelfForcingConfig()

    def weight(self, step: int) -> float:
        """Return the global self-forcing loss multiplier for a train step."""

        cfg = self.config
        if step < cfg.warmup_steps:
            return cfg.start_weight
        if cfg.ramp_steps <= 0:
            return cfg.end_weight

        progress = min(1.0, max(0.0, (step - cfg.warmup_steps) / cfg.ramp_steps))
        smooth_progress = 0.5 - 0.5 * math.cos(math.pi * progress)
        return cfg.start_weight + (cfg.end_weight - cfg.start_weight) * smooth_progress


def compute_token_distance_weights(
    generated_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *,
    temperature: float = 0.25,
    max_weight: float = 2.0,
    eps: float = 1e-8,
) -> "torch.Tensor":
    """Convert generated-vs-target token distance into per-token loss weights.

    The farther a self-forced token drifts from the teacher-forced target, the
    higher its correction weight becomes. This matches the user's idea of
    gradually exposing accumulated bias and penalizing it more strongly.
    """

    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for token distance weights")

    if generated_tokens.shape != target_tokens.shape:
        raise ValueError(
            "`generated_tokens` and `target_tokens` must have the same shape, "
            f"got {tuple(generated_tokens.shape)} and {tuple(target_tokens.shape)}"
        )

    if generated_tokens.dtype in (torch.long, torch.int, torch.int64):
        distance = (generated_tokens != target_tokens).to(torch.float32)
    else:
        distance = 1.0 - F.cosine_similarity(generated_tokens, target_tokens, dim=-1, eps=eps)
        distance = distance.clamp_min(0.0)

    weights = 1.0 + distance / max(temperature, eps)
    return weights.clamp(max=max_weight)
