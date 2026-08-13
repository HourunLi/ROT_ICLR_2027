"""Alignment losses for RoT temporal and set-level reasoning tokens."""

from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - lets docs import without torch.
    torch = None
    nn = object
    F = None

from .config import ROTAlignmentConfig
from .self_forcing import SelfForcingScheduler, compute_token_distance_weights

_ModuleBase = nn.Module if torch is not None else object


@dataclass(frozen=True)
class ROTAlignmentLossOutput:
    """Structured loss output for logging and trainer handoff."""

    total: "torch.Tensor"
    point_alignment: "torch.Tensor"
    triplet: "torch.Tensor"
    mmd: "torch.Tensor"
    self_forcing: "torch.Tensor"
    self_forcing_global_weight: float

    def metrics(self) -> dict[str, float]:
        """Return detached scalar metrics."""

        return {
            "loss/total": float(self.total.detach().cpu()),
            "loss/point_alignment": float(self.point_alignment.detach().cpu()),
            "loss/triplet": float(self.triplet.detach().cpu()),
            "loss/mmd": float(self.mmd.detach().cpu()),
            "loss/self_forcing": float(self.self_forcing.detach().cpu()),
            "loss/self_forcing_global_weight": self.self_forcing_global_weight,
        }


class ROTAlignmentLoss(_ModuleBase):
    """Composite objective for the proposed RoT extension.

    Inputs are already-embedded tokens, so this class is agnostic to whether the
    upstream model is official RoT, Qwen-VL, a small smoke-test encoder, or a
    future video-rendering backbone.
    """

    def __init__(self, config: ROTAlignmentConfig | None = None) -> None:
        if torch is None:
            raise ModuleNotFoundError("PyTorch is required for ROTAlignmentLoss")
        super().__init__()
        self.config = config or ROTAlignmentConfig()
        self.scheduler = SelfForcingScheduler(self.config.self_forcing)

    def forward(
        self,
        predicted_tokens: "torch.Tensor",
        positive_tokens: "torch.Tensor",
        *,
        negative_tokens: "torch.Tensor | None" = None,
        self_forced_tokens: "torch.Tensor | None" = None,
        teacher_forced_tokens: "torch.Tensor | None" = None,
        step: int = 0,
    ) -> ROTAlignmentLossOutput:
        """Compute the full alignment loss.

        Shape convention:
            predicted_tokens: [batch, tokens, dim]
            positive_tokens: [batch, tokens, dim]
            negative_tokens: [batch, negatives, tokens, dim] or [batch, tokens, dim]
        """

        zero = predicted_tokens.new_tensor(0.0)
        point = F.smooth_l1_loss(predicted_tokens, positive_tokens)

        triplet = zero
        if negative_tokens is not None:
            triplet = triplet_order_loss(
                predicted_tokens,
                positive_tokens,
                negative_tokens,
                margin=self.config.triplet_margin,
            )

        mmd = maximum_mean_discrepancy(
            predicted_tokens,
            positive_tokens,
            bandwidth=self.config.mmd_bandwidth,
        )

        sf_loss = zero
        sf_weight = self.scheduler.weight(step)
        if self_forced_tokens is not None and teacher_forced_tokens is not None:
            sf_loss = weighted_self_forcing_loss(
                self_forced_tokens,
                teacher_forced_tokens,
                temperature=self.config.self_forcing.distance_temperature,
                max_weight=self.config.self_forcing.max_distance_weight,
            )

        total = (
            self.config.point_alignment_weight * point
            + self.config.triplet_weight * triplet
            + self.config.mmd_weight * mmd
            + self.config.self_forcing_weight * sf_weight * sf_loss
        )
        return ROTAlignmentLossOutput(
            total=total,
            point_alignment=point,
            triplet=triplet,
            mmd=mmd,
            self_forcing=sf_loss,
            self_forcing_global_weight=sf_weight,
        )


def triplet_order_loss(
    anchor_tokens: "torch.Tensor",
    positive_tokens: "torch.Tensor",
    negative_tokens: "torch.Tensor",
    *,
    margin: float = 0.2,
) -> "torch.Tensor":
    """VideoComp-inspired loss that ranks correct order above disrupted order."""

    anchor = _order_signature(anchor_tokens)
    positive = _order_signature(positive_tokens)

    if negative_tokens.dim() == 4:
        batch, negatives, tokens, dim = negative_tokens.shape
        negative = _order_signature(negative_tokens.reshape(batch * negatives, tokens, dim))
        anchor = anchor[:, None, :].expand(batch, negatives, -1).reshape(batch * negatives, -1)
        positive = positive[:, None, :].expand(batch, negatives, -1).reshape(batch * negatives, -1)
    elif negative_tokens.dim() == 3:
        negative = _order_signature(negative_tokens)
    else:
        raise ValueError("`negative_tokens` must be rank 3 or 4")

    pos_distance = 1.0 - F.cosine_similarity(anchor, positive, dim=-1)
    neg_distance = 1.0 - F.cosine_similarity(anchor, negative, dim=-1)
    return F.relu(pos_distance - neg_distance + margin).mean()


def maximum_mean_discrepancy(
    predicted_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *,
    bandwidth: float | None = None,
) -> "torch.Tensor":
    """Set-level token distribution alignment with an RBF-kernel MMD."""

    predicted = _flatten_tokens(predicted_tokens)
    target = _flatten_tokens(target_tokens)

    if bandwidth is None:
        with torch.no_grad():
            joint = torch.cat([predicted, target], dim=0)
            pairwise = torch.pdist(joint, p=2).pow(2)
            positive = pairwise[pairwise > 0]
            bandwidth = float(positive.median().clamp_min(1e-6)) if positive.numel() else 1.0

    gamma = 1.0 / (2.0 * max(float(bandwidth), 1e-6))
    xx = _rbf_kernel(predicted, predicted, gamma)
    yy = _rbf_kernel(target, target, gamma)
    xy = _rbf_kernel(predicted, target, gamma)
    return xx.mean() + yy.mean() - 2.0 * xy.mean()


def weighted_self_forcing_loss(
    self_forced_tokens: "torch.Tensor",
    teacher_forced_tokens: "torch.Tensor",
    *,
    temperature: float = 0.25,
    max_weight: float = 2.0,
) -> "torch.Tensor":
    """Token-level correction loss for accumulated autoregressive bias."""

    weights = compute_token_distance_weights(
        self_forced_tokens.detach(),
        teacher_forced_tokens.detach(),
        temperature=temperature,
        max_weight=max_weight,
    )
    token_loss = F.smooth_l1_loss(
        self_forced_tokens,
        teacher_forced_tokens,
        reduction="none",
    ).mean(dim=-1)
    return (token_loss * weights).mean()


def _order_signature(tokens: "torch.Tensor") -> "torch.Tensor":
    """Build a compact sequence representation that changes under reordering."""

    sequence_length = tokens.shape[-2]
    positions = torch.linspace(
        -1.0,
        1.0,
        sequence_length,
        device=tokens.device,
        dtype=tokens.dtype,
    )
    view_shape = (1,) * (tokens.dim() - 2) + (sequence_length, 1)
    positions = positions.view(view_shape)

    content = tokens.mean(dim=-2)
    ordered = (tokens * positions).mean(dim=-2)
    boundary = tokens[..., -1, :] - tokens[..., 0, :]
    return F.normalize(torch.cat([content, ordered, boundary], dim=-1), dim=-1)


def _flatten_tokens(tokens: "torch.Tensor") -> "torch.Tensor":
    if tokens.dim() < 2:
        raise ValueError("token tensor must have at least 2 dimensions")
    return tokens.reshape(-1, tokens.shape[-1])


def _rbf_kernel(x: "torch.Tensor", y: "torch.Tensor", gamma: float) -> "torch.Tensor":
    distance = torch.cdist(x, y, p=2).pow(2)
    return torch.exp(-gamma * distance)
