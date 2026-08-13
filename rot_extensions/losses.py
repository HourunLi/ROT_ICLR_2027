"""Alignment losses for RoT temporal and set-level reasoning tokens."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - lets docs import without torch.
    torch = None
    nn = object
    F = None

from .config import ROTAlignmentConfig
from .negative_sampling import negative_rank_tensor
from .self_forcing import RolloutAlignmentScheduler

_ModuleBase = nn.Module if torch is not None else object


@dataclass(frozen=True)
class ROTAlignmentLossOutput:
    """Structured loss output for logging and trainer handoff."""

    total: "torch.Tensor"
    point_alignment: "torch.Tensor"
    preference: "torch.Tensor"
    set_alignment: "torch.Tensor"
    rollout_alignment: "torch.Tensor"
    rollout_global_weight: float

    @property
    def triplet(self) -> "torch.Tensor":
        """Backward-compatible name for the preference term."""

        return self.preference

    @property
    def mmd(self) -> "torch.Tensor":
        """Backward-compatible name for the set-alignment term."""

        return self.set_alignment

    @property
    def self_forcing(self) -> "torch.Tensor":
        """Backward-compatible name for rollout alignment."""

        return self.rollout_alignment

    @property
    def self_forcing_global_weight(self) -> float:
        """Backward-compatible name for rollout curriculum weight."""

        return self.rollout_global_weight

    def metrics(self) -> dict[str, float]:
        """Return detached scalar metrics."""

        return {
            "loss/total": float(self.total.detach().cpu()),
            "loss/point_alignment": float(self.point_alignment.detach().cpu()),
            "loss/preference": float(self.preference.detach().cpu()),
            "loss/set_alignment": float(self.set_alignment.detach().cpu()),
            "loss/rollout_alignment": float(self.rollout_alignment.detach().cpu()),
            "loss/rollout_global_weight": self.rollout_global_weight,
        }


class ROTAlignmentLoss(_ModuleBase):
    """Composite objective for the corrected RoT extension.

    This class keeps the objective tensor-level and model-agnostic. It does not
    implement the Self-Forcing paper's DMD/SiD/GAN objective; the rollout term
    is a holistic sequence/set alignment hook for future RoT rollouts.
    """

    def __init__(self, config: ROTAlignmentConfig | None = None) -> None:
        if torch is None:
            raise ModuleNotFoundError("PyTorch is required for ROTAlignmentLoss")
        super().__init__()
        self.config = config or ROTAlignmentConfig()
        self.scheduler = RolloutAlignmentScheduler(self.config.rollout)

    def forward(
        self,
        predicted_tokens: "torch.Tensor",
        positive_tokens: "torch.Tensor",
        *,
        negative_tokens: "torch.Tensor | None" = None,
        negative_ranks: "torch.Tensor | None" = None,
        negative_metadata: "Sequence[Sequence[Mapping[str, object]]] | None" = None,
        set_predicted_tokens: "torch.Tensor | None" = None,
        set_target_tokens: "torch.Tensor | None" = None,
        rollout_tokens: "torch.Tensor | None" = None,
        rollout_target_tokens: "torch.Tensor | None" = None,
        self_forced_tokens: "torch.Tensor | None" = None,
        teacher_forced_tokens: "torch.Tensor | None" = None,
        step: int = 0,
    ) -> ROTAlignmentLossOutput:
        """Compute the full alignment loss.

        Shape convention:
            predicted_tokens: [batch, tokens, dim]
            positive_tokens: [batch, tokens, dim]
            negative_tokens: [batch, negatives, tokens, dim] or [batch, tokens, dim]
            negative_ranks: [batch, negatives] or [negatives], lower is milder
            negative_metadata: grouped negative sample metadata used to build
                `negative_ranks` before tensorization

        `self_forced_tokens` and `teacher_forced_tokens` are accepted only as a
        compatibility alias for `rollout_tokens` and `rollout_target_tokens`.
        """

        zero = predicted_tokens.new_tensor(0.0)
        point = F.smooth_l1_loss(predicted_tokens, positive_tokens)

        preference = zero
        if negative_tokens is not None:
            resolved_negative_ranks = negative_ranks
            if resolved_negative_ranks is None and negative_metadata is not None:
                resolved_negative_ranks = negative_rank_tensor(
                    negative_metadata,
                    device=negative_tokens.device,
                )
            preference = hierarchical_preference_loss(
                predicted_tokens,
                positive_tokens,
                negative_tokens,
                negative_ranks=resolved_negative_ranks,
                require_negative_ranks=self.config.require_negative_ranks,
                order_margin=self.config.order_margin,
                hierarchy_margin=self.config.hierarchy_margin,
                transition_weight=self.config.preference_transition_weight,
            )

        set_alignment = zero
        if _alignment_term_enabled(self.config.set_alignment_weight, self.config.set_alignment_type):
            set_predicted, set_target = _resolve_content_set_tokens(
                predicted_tokens,
                positive_tokens,
                set_predicted_tokens,
                set_target_tokens,
                require_content_views=self.config.require_set_content_views,
            )
            set_alignment = content_set_alignment_loss(
                set_predicted,
                set_target,
                loss_type=self.config.set_alignment_type,
                bandwidth=self.config.mmd_bandwidth,
            )

        if rollout_tokens is None and self_forced_tokens is not None:
            rollout_tokens = self_forced_tokens
        if rollout_target_tokens is None and teacher_forced_tokens is not None:
            rollout_target_tokens = teacher_forced_tokens

        rollout_alignment = zero
        rollout_weight = self.scheduler.weight(step)
        if rollout_tokens is not None or rollout_target_tokens is not None:
            if rollout_tokens is None or rollout_target_tokens is None:
                raise ValueError("rollout alignment requires both rollout_tokens and rollout_target_tokens")
            rollout_alignment = rollout_holistic_alignment_loss(
                rollout_tokens,
                rollout_target_tokens,
                loss_type=self.config.rollout.loss_type,
                detach_target=self.config.rollout.detach_target,
                bandwidth=self.config.mmd_bandwidth,
            )

        total = (
            self.config.point_alignment_weight * point
            + self.config.preference_weight * preference
            + self.config.set_alignment_weight * set_alignment
            + self.config.rollout_alignment_weight * rollout_weight * rollout_alignment
        )
        return ROTAlignmentLossOutput(
            total=total,
            point_alignment=point,
            preference=preference,
            set_alignment=set_alignment,
            rollout_alignment=rollout_alignment,
            rollout_global_weight=rollout_weight,
        )


def hierarchical_preference_loss(
    anchor_tokens: "torch.Tensor",
    positive_tokens: "torch.Tensor",
    negative_tokens: "torch.Tensor",
    *,
    negative_ranks: "torch.Tensor | None" = None,
    require_negative_ranks: bool = True,
    order_margin: float = 0.2,
    hierarchy_margin: float = 0.1,
    transition_weight: float = 0.5,
) -> "torch.Tensor":
    """VideoComp-style hierarchical pairwise preference loss.

    The first term prefers the positive sequence over every negative. The second
    term preserves negative severity ordering, e.g. adjacent swap should remain
    closer than rotation, which should remain closer than full reverse.

    `order_margin` and `hierarchy_margin` are compared against
    `order_aware_sequence_similarity` gaps, which are averaged over the token
    (and token-transition) axis. A single localized corruption such as one
    adjacent swap only perturbs O(1) of those positions, so the achievable gap
    shrinks roughly as O(1/tokens) as the sequence gets longer, even for a
    perfectly trained model. Margins validated against short sequences (e.g.
    this repo's 4-8 token unit tests) can be mathematically unreachable at
    RoT's real latent-token counts (32 or 64), leaving `loss/preference` with a
    non-zero floor for adjacent-swap negatives that no amount of training
    removes. Call `estimate_order_margin_ceiling(your_token_count)` before
    trusting the default margins at your real scale.
    """

    if negative_tokens.dim() == 3:
        negative_tokens = negative_tokens[:, None, :, :]
    if negative_tokens.dim() != 4:
        raise ValueError("`negative_tokens` must be rank 3 or 4")

    batch, negatives, tokens, dim = negative_tokens.shape
    if anchor_tokens.shape != (batch, tokens, dim):
        raise ValueError(
            "`anchor_tokens` must match the negative token sequence shape, "
            f"got {tuple(anchor_tokens.shape)} and negatives {tuple(negative_tokens.shape)}"
        )
    if positive_tokens.shape != (batch, tokens, dim):
        raise ValueError(
            "`positive_tokens` must match the negative token sequence shape, "
            f"got {tuple(positive_tokens.shape)} and negatives {tuple(negative_tokens.shape)}"
        )

    sim_pos = order_aware_sequence_similarity(
        anchor_tokens,
        positive_tokens,
        transition_weight=transition_weight,
    )[:, None]
    anchor = anchor_tokens[:, None, :, :].expand(batch, negatives, tokens, dim)
    sim_neg = order_aware_sequence_similarity(
        anchor,
        negative_tokens,
        transition_weight=transition_weight,
    )
    positive_vs_negative = F.relu(order_margin + sim_neg - sim_pos).mean()

    ranks = _prepare_negative_ranks(
        negative_ranks,
        batch=batch,
        negatives=negatives,
        device=negative_tokens.device,
        require_negative_ranks=require_negative_ranks and hierarchy_margin > 0.0,
    )
    hierarchy = _hierarchy_loss(sim_neg, ranks, margin=hierarchy_margin)
    return positive_vs_negative + hierarchy


def triplet_order_loss(
    anchor_tokens: "torch.Tensor",
    positive_tokens: "torch.Tensor",
    negative_tokens: "torch.Tensor",
    *,
    margin: float = 0.2,
) -> "torch.Tensor":
    """Compatibility wrapper around hierarchical_preference_loss."""

    return hierarchical_preference_loss(
        anchor_tokens,
        positive_tokens,
        negative_tokens,
        require_negative_ranks=False,
        order_margin=margin,
        hierarchy_margin=0.0,
        transition_weight=0.5,
    )


def order_aware_sequence_similarity(
    left_tokens: "torch.Tensor",
    right_tokens: "torch.Tensor",
    *,
    transition_weight: float = 0.5,
) -> "torch.Tensor":
    """Compare sequences with both aligned token and transition information."""

    if left_tokens.shape != right_tokens.shape:
        raise ValueError(
            "`left_tokens` and `right_tokens` must have the same shape, "
            f"got {tuple(left_tokens.shape)} and {tuple(right_tokens.shape)}. "
            "Pad/mask variable-length segment negatives before using the "
            "order-aware preference loss."
        )

    left = F.normalize(left_tokens, dim=-1)
    right = F.normalize(right_tokens, dim=-1)
    aligned = (left * right).sum(dim=-1).mean(dim=-1)

    if left_tokens.shape[-2] < 2:
        return aligned

    left_delta = F.normalize(left_tokens[..., 1:, :] - left_tokens[..., :-1, :], dim=-1)
    right_delta = F.normalize(right_tokens[..., 1:, :] - right_tokens[..., :-1, :], dim=-1)
    transition = (left_delta * right_delta).sum(dim=-1).mean(dim=-1)
    return (1.0 - transition_weight) * aligned + transition_weight * transition


def estimate_order_margin_ceiling(
    tokens: int,
    dim: int = 32,
    *,
    corruption: str = "adjacent_swap",
    transition_weight: float = 0.5,
    trials: int = 256,
    device: "torch.device | str | None" = None,
) -> float:
    """Monte Carlo ceiling for `order_aware_sequence_similarity` gaps.

    Estimates, for random Gaussian token sequences of length `tokens`, the
    expected `similarity(x, x) - similarity(x, corrupted(x))` gap for the
    requested corruption type. This is the gap a *perfectly trained* model
    could realistically reach (predicted tokens exactly equal to the correct
    rendering), so it is an upper bound on what `order_margin` or
    `hierarchy_margin` can achieve for that corruption at this token count.

    `corruption="adjacent_swap"` is the recommended check: it is the mildest
    corruption this repo generates (see `negative_sampling.NegativeSampleConfig`)
    and therefore gives the smallest, most binding ceiling. If a configured
    margin exceeds this estimate, `positive_vs_negative` in
    `hierarchical_preference_loss` will have a non-zero floor for adjacent-swap
    negatives regardless of model quality -- not a sign of a bug, but a
    scale/margin mismatch worth knowing about before spending a training run
    on it.

    This is a diagnostic over random (untrained) embeddings, not a property of
    any specific model. Treat the result as a rough scale check, not an exact
    bound: a trained model's actual token geometry can differ from Gaussian
    noise.
    """

    if torch is None:
        raise ModuleNotFoundError("PyTorch is required for margin calibration")
    if tokens < 2:
        raise ValueError("`tokens` must be at least 2 to define an ordering")
    if trials < 1:
        raise ValueError("`trials` must be at least 1")

    gaps = torch.empty(trials, device=device)
    for trial in range(trials):
        anchor = torch.randn(1, tokens, dim, device=device)
        corrupted = _apply_corruption(anchor, corruption)
        same = order_aware_sequence_similarity(anchor, anchor, transition_weight=transition_weight)
        disrupted = order_aware_sequence_similarity(anchor, corrupted, transition_weight=transition_weight)
        gaps[trial] = (same - disrupted).squeeze()
    return float(gaps.mean())


def _apply_corruption(tokens: "torch.Tensor", corruption: str) -> "torch.Tensor":
    """Apply one `negative_sampling`-style corruption to a `[1, K, dim]` sequence."""

    sequence_length = tokens.shape[-2]
    if corruption == "adjacent_swap":
        if sequence_length < 2:
            raise ValueError("adjacent_swap requires at least 2 tokens")
        index = sequence_length // 2
        partner = index + 1 if index + 1 < sequence_length else index - 1
        corrupted = tokens.clone()
        corrupted[:, index], corrupted[:, partner] = (
            corrupted[:, partner].clone(),
            corrupted[:, index].clone(),
        )
        return corrupted
    if corruption == "rotation":
        return tokens.roll(shifts=-1, dims=-2)
    if corruption == "reverse":
        return torch.flip(tokens, dims=[-2])
    raise ValueError(f"unknown corruption {corruption!r}; expected adjacent_swap, rotation, or reverse")


def content_set_alignment_loss(
    predicted_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *,
    loss_type: str = "chamfer",
    bandwidth: float | None = None,
) -> "torch.Tensor":
    """Per-sample content-view set alignment.

    Use this on content-only/position-stripped token views when order supervision
    is handled by the preference loss. That avoids asking the same embedding
    subspace to be both permutation-sensitive and permutation-invariant. A
    clone, detach, rescale, or per-feature affine copy of the ordered stream
    (mean-centering included) is not a valid content view; see
    `_reject_ordered_view_leakage`. This check is a runtime lint, not a proof:
    it can only catch views that are numerically explainable as an affine
    function of the ordered stream. It cannot verify that a distinct, non-affine
    (e.g. learned) view has actually discarded positional information -- that
    remains an architecture-level claim to validate by ablation (see
    `docs/HANDOFF.md`).
    """

    return _per_sample_set_alignment_loss(
        predicted_tokens,
        target_tokens,
        loss_type=loss_type,
        bandwidth=bandwidth,
    )


def _per_sample_set_alignment_loss(
    predicted_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *,
    loss_type: str,
    bandwidth: float | None,
) -> "torch.Tensor":
    if predicted_tokens.dim() != 3 or target_tokens.dim() != 3:
        raise ValueError("set alignment expects [batch, tokens, dim] tensors")
    if predicted_tokens.shape[0] != target_tokens.shape[0]:
        raise ValueError("predicted and target batches must have the same size")

    normalized_type = loss_type.lower()
    if normalized_type == "chamfer":
        return chamfer_token_distance(predicted_tokens, target_tokens)
    if normalized_type == "mmd":
        return maximum_mean_discrepancy(predicted_tokens, target_tokens, bandwidth=bandwidth)
    if normalized_type in {"none", "off", "disabled"}:
        return predicted_tokens.new_tensor(0.0)
    raise ValueError(f"unknown set alignment loss type: {loss_type}")


def set_alignment_loss(
    predicted_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *,
    loss_type: str = "chamfer",
    bandwidth: float | None = None,
) -> "torch.Tensor":
    """Backward-compatible alias for content-view set alignment."""

    return content_set_alignment_loss(
        predicted_tokens,
        target_tokens,
        loss_type=loss_type,
        bandwidth=bandwidth,
    )


def chamfer_token_distance(
    predicted_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
) -> "torch.Tensor":
    """Bidirectional nearest-neighbor token coverage, averaged per sample."""

    distances = torch.cdist(predicted_tokens, target_tokens, p=2).pow(2)
    pred_to_target = distances.min(dim=2).values.mean(dim=1)
    target_to_pred = distances.min(dim=1).values.mean(dim=1)
    return 0.5 * (pred_to_target + target_to_pred).mean()


def maximum_mean_discrepancy(
    predicted_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *,
    bandwidth: float | None = None,
) -> "torch.Tensor":
    """Per-sample RBF-kernel MMD, averaged over the batch.

    The bandwidth (when not fixed) is still resolved with one small
    `no_grad` Python-side call per sample -- `_sample_bandwidth` needs a
    per-sample median over a ragged number of strictly-positive pairwise
    distances, which does not vectorize cleanly across a batch. The kernel
    matrices that actually carry gradients are computed with a single batched
    `torch.cdist` call instead of a per-sample loop.
    """

    if predicted_tokens.dim() != 3 or target_tokens.dim() != 3:
        raise ValueError("MMD expects [batch, tokens, dim] tensors")
    if predicted_tokens.shape[0] != target_tokens.shape[0]:
        raise ValueError("predicted and target batches must have the same size")

    batch = predicted_tokens.shape[0]
    if bandwidth is not None:
        gamma_value = 1.0 / (2.0 * max(float(bandwidth), 1e-6))
        gammas = predicted_tokens.new_full((batch,), gamma_value)
    else:
        with torch.no_grad():
            gammas = predicted_tokens.new_tensor(
                [
                    1.0 / (2.0 * max(_sample_bandwidth(predicted, target, None), 1e-6))
                    for predicted, target in zip(predicted_tokens, target_tokens)
                ]
            )
    gammas = gammas.view(batch, 1, 1)

    xx = torch.exp(-gammas * torch.cdist(predicted_tokens, predicted_tokens, p=2).pow(2))
    yy = torch.exp(-gammas * torch.cdist(target_tokens, target_tokens, p=2).pow(2))
    xy = torch.exp(-gammas * torch.cdist(predicted_tokens, target_tokens, p=2).pow(2))
    per_sample = xx.mean(dim=(1, 2)) + yy.mean(dim=(1, 2)) - 2.0 * xy.mean(dim=(1, 2))
    return per_sample.mean()


def rollout_holistic_alignment_loss(
    rollout_tokens: "torch.Tensor",
    target_tokens: "torch.Tensor",
    *,
    loss_type: str = "chamfer",
    detach_target: bool = True,
    bandwidth: float | None = None,
) -> "torch.Tensor":
    """Holistic rollout alignment for self-generated reasoning tokens.

    This is not the DMD/SiD/GAN objective from Self-Forcing. It is a safer RoT
    hook that compares full rollout token sets/sequences without index-wise
    distance reweighting against teacher-forced tokens.
    """

    target = target_tokens.detach() if detach_target else target_tokens
    return _per_sample_set_alignment_loss(
        rollout_tokens,
        target,
        loss_type=loss_type,
        bandwidth=bandwidth,
    )


def _prepare_negative_ranks(
    ranks: "torch.Tensor | None",
    *,
    batch: int,
    negatives: int,
    device: "torch.device",
    require_negative_ranks: bool,
) -> "torch.Tensor":
    if ranks is None:
        if require_negative_ranks and negatives > 1:
            raise ValueError(
                "`negative_ranks` are required when hierarchical preference is enabled. "
                "Pass rank metadata from `preference_ranks_from_negatives`, "
                "`negative_rank_tensor`, or set `require_negative_ranks=False` for "
                "an explicit flat preference ablation."
            )
        return torch.ones((batch, negatives), device=device)

    ranks = ranks.to(device=device, dtype=torch.float32)
    if ranks.dim() == 1:
        if ranks.numel() != negatives:
            raise ValueError("rank vector length must match the negative dimension")
        ranks = ranks[None, :].expand(batch, negatives)
    elif ranks.shape != (batch, negatives):
        raise ValueError(
            "`negative_ranks` must be shaped [negatives] or [batch, negatives], "
            f"got {tuple(ranks.shape)}"
        )
    if require_negative_ranks and negatives > 1:
        has_hierarchy = (ranks[:, :, None] < ranks[:, None, :]).any(dim=(1, 2))
        if not bool(has_hierarchy.all()):
            raise ValueError(
                "`negative_ranks` must contain at least two severity levels per "
                "batch row when hierarchical preference is enabled"
            )
    return ranks


def _alignment_term_enabled(weight: float, loss_type: str) -> bool:
    return weight != 0.0 and loss_type.lower() not in {"none", "off", "disabled"}


def _resolve_content_set_tokens(
    predicted_tokens: "torch.Tensor",
    positive_tokens: "torch.Tensor",
    set_predicted_tokens: "torch.Tensor | None",
    set_target_tokens: "torch.Tensor | None",
    *,
    require_content_views: bool,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    missing_view = set_predicted_tokens is None or set_target_tokens is None
    if missing_view:
        if require_content_views:
            raise ValueError(
                "stage-1 set alignment is permutation-invariant and requires explicit "
                "`set_predicted_tokens` and `set_target_tokens` content-only views. "
                "Set `set_alignment_weight=0.0` to disable it, or set "
                "`require_set_content_views=False` only for a deliberate ablation."
            )
        return predicted_tokens, positive_tokens

    if require_content_views:
        _reject_ordered_view_leakage(
            ordered_tokens=predicted_tokens,
            set_tokens=set_predicted_tokens,
            name="set_predicted_tokens",
        )
        _reject_ordered_view_leakage(
            ordered_tokens=positive_tokens,
            set_tokens=set_target_tokens,
            name="set_target_tokens",
        )
    return set_predicted_tokens, set_target_tokens


_MIN_TOKENS_FOR_AFFINE_LEAKAGE_CHECK = 4


def _reject_ordered_view_leakage(
    *,
    ordered_tokens: "torch.Tensor",
    set_tokens: "torch.Tensor",
    name: str,
) -> None:
    """Reject common fake content views that preserve the ordered token stream.

    This is necessarily a heuristic, not a formal proof of permutation
    invariance: it can only catch views that are numerically reconstructible
    from the ordered stream through a per-sample, per-feature affine map
    (identity, clone/detach, uniform rescaling, mean-centering, or any
    combination `scale * ordered + offset` applied identically to every
    token). All of those preserve full per-token identity -- and therefore
    full order information -- because the transform is invertible per token.
    A distinct tensor that fails this check is not thereby proven to be a
    genuine content-only view; it has only cleared the cheapest, most common
    accidental reuses (see `docs/HANDOFF.md` for why a static tensor pair can
    never fully certify "this view forgot which position produced which row").
    """

    if set_tokens is ordered_tokens:
        raise ValueError(
            f"`{name}` must come from a content-only or position-stripped branch, "
            "not the ordered token tensor itself."
        )

    if set_tokens.shape != ordered_tokens.shape:
        return

    ordered = ordered_tokens.detach()
    view = set_tokens.detach()
    if torch.allclose(view, ordered, rtol=1e-5, atol=1e-6):
        raise ValueError(
            f"`{name}` is numerically identical to the ordered token stream. "
            "A clone, detach, or direct alias is not a content-only view."
        )

    tokens = ordered.shape[-2]
    if tokens < _MIN_TOKENS_FOR_AFFINE_LEAKAGE_CHECK:
        # With too few tokens, a per-feature affine fit is trivially exact
        # (2 points always lie on some line) regardless of whether `view` is
        # genuinely unrelated to `ordered`, so the fit below would false-flag
        # legitimate content views. Skip it; the identity/allclose check above
        # still applies at any token count.
        return

    scale, offset = _fit_per_feature_affine(ordered, view)
    reconstructed = ordered * scale + offset
    if torch.allclose(view, reconstructed, rtol=1e-4, atol=1e-5):
        raise ValueError(
            f"`{name}` is explainable as `scale * ordered + offset` (a "
            "per-feature affine transform shared across all tokens, which "
            "covers cloning, detaching, uniform rescaling, and mean-centering "
            "as special cases). This kind of transform is invertible per "
            "token, so it preserves full order information and is not a "
            "content-only view."
        )


def _fit_per_feature_affine(
    ordered: "torch.Tensor",
    view: "torch.Tensor",
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Least-squares per-sample, per-feature `view ~= scale * ordered + offset`.

    `scale`/`offset` are fit independently per batch sample and per feature
    channel, using the token axis as the regression's data points. This is
    the affine map (if any) most favorable to triggering the leakage check
    above, so failing to find a good fit is meaningful evidence `view` is not
    a disguised affine copy of `ordered`.
    """

    ordered_mean = ordered.mean(dim=-2, keepdim=True)
    view_mean = view.mean(dim=-2, keepdim=True)
    ordered_centered = ordered - ordered_mean
    view_centered = view - view_mean
    denominator = (ordered_centered**2).sum(dim=-2, keepdim=True).clamp_min(1e-12)
    scale = (ordered_centered * view_centered).sum(dim=-2, keepdim=True) / denominator
    offset = view_mean - scale * ordered_mean
    return scale, offset


def _hierarchy_loss(
    similarities: "torch.Tensor",
    ranks: "torch.Tensor",
    *,
    margin: float,
) -> "torch.Tensor":
    milder = ranks[:, :, None] < ranks[:, None, :]
    if not milder.any():
        return similarities.new_tensor(0.0)

    sim_mild = similarities[:, :, None]
    sim_severe = similarities[:, None, :]
    penalties = F.relu(margin + sim_severe - sim_mild)
    return penalties[milder].mean()


def _sample_bandwidth(
    predicted: "torch.Tensor",
    target: "torch.Tensor",
    bandwidth: float | None,
) -> float:
    if bandwidth is not None:
        return float(bandwidth)

    with torch.no_grad():
        joint = torch.cat([predicted, target], dim=0)
        pairwise = torch.pdist(joint, p=2).pow(2)
        positive = pairwise[pairwise > 0]
        if not positive.numel():
            return 1.0
        return float(positive.median().clamp_min(1e-6))
