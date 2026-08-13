"""Research extensions for Render-of-Thought alignment."""

from .config import ROTAlignmentConfig, RolloutAlignmentConfig, SelfForcingConfig
from .losses import ROTAlignmentLoss, ROTAlignmentLossOutput
from .negative_sampling import NegativeSampleConfig, RotSample, make_order_negatives
from .self_forcing import (
    RolloutAlignmentScheduler,
    SelfForcingScheduler,
    binary_token_drift,
    compute_token_distance_weights,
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
    "binary_token_drift",
    "compute_token_distance_weights",
    "make_order_negatives",
]
