"""Research extensions for Render-of-Thought alignment."""

from .config import ROTAlignmentConfig, RolloutAlignmentConfig, SelfForcingConfig
from .losses import (
    ROTAlignmentLoss,
    ROTAlignmentLossOutput,
    content_set_alignment_loss,
    estimate_order_margin_ceiling,
    rollout_holistic_alignment_loss,
)
from .negative_sampling import (
    NegativeSampleConfig,
    RotSample,
    batch_preference_ranks,
    make_order_negatives,
    negative_rank_tensor,
    preference_ranks_from_negatives,
)
from .self_forcing import (
    RolloutAlignmentScheduler,
    SelfForcingScheduler,
    binary_token_drift,
)

__all__ = [
    "NegativeSampleConfig",
    "ROTAlignmentConfig",
    "ROTAlignmentLoss",
    "ROTAlignmentLossOutput",
    "RolloutAlignmentConfig",
    "RolloutAlignmentScheduler",
    "RotSample",
    "SelfForcingConfig",
    "SelfForcingScheduler",
    "batch_preference_ranks",
    "binary_token_drift",
    "content_set_alignment_loss",
    "estimate_order_margin_ceiling",
    "make_order_negatives",
    "negative_rank_tensor",
    "preference_ranks_from_negatives",
    "rollout_holistic_alignment_loss",
]
