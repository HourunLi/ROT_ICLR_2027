"""Research extensions for Render-of-Thought alignment."""

from __future__ import annotations

from typing import Any

from .config import ROTAlignmentConfig, RolloutAlignmentConfig, SelfForcingConfig
from .negative_sampling import (
    NegativeSampleConfig,
    RotSample,
    batch_preference_ranks,
    make_order_negatives,
    negative_rank_tensor,
    preference_ranks_from_negatives,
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
    "estimate_order_gap_scale",
    "make_order_negatives",
    "negative_rank_tensor",
    "preference_ranks_from_negatives",
    "rollout_holistic_alignment_loss",
]

# `.config` and `.negative_sampling` have no torch dependency and are
# imported eagerly above, so plain dataclass/data-prep usage -- including
# `import rot_extensions` itself, `from rot_extensions.negative_sampling
# import RotSample`, and scripts/prepare_order_negatives.py -- never
# triggers a `torch` import. `.losses` and `.self_forcing` do depend on
# torch, so their exports are resolved lazily (PEP 562) on first attribute
# access instead. This matters beyond raw import speed: if `torch` is
# installed but fails to *initialize* in a sandboxed environment (e.g. an
# OMP shared-memory error), that failure is not a `ModuleNotFoundError` and
# is not caught by the `try/except ModuleNotFoundError` guards inside
# losses.py/self_forcing.py -- it would otherwise crash any import of this
# package, including pure-Python negative-sampling usage that never touches
# a tensor.
_LOSSES_EXPORTS = frozenset(
    {
        "ROTAlignmentLoss",
        "ROTAlignmentLossOutput",
        "content_set_alignment_loss",
        "estimate_order_gap_scale",
        "rollout_holistic_alignment_loss",
    }
)
_SELF_FORCING_EXPORTS = frozenset(
    {
        "RolloutAlignmentScheduler",
        "SelfForcingScheduler",
        "binary_token_drift",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LOSSES_EXPORTS:
        from . import losses

        return getattr(losses, name)
    if name in _SELF_FORCING_EXPORTS:
        from . import self_forcing

        return getattr(self_forcing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
