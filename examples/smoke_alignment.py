"""Tiny smoke example for the corrected RoT alignment loss.

Run this after installing PyTorch:

    python examples/smoke_alignment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rot_extensions import (
    ROTAlignmentConfig,
    ROTAlignmentLoss,
    RolloutAlignmentConfig,
    estimate_order_gap_scale,
)


def main() -> None:
    torch.manual_seed(7)
    batch, negatives, tokens, dim = 2, 3, 4, 8

    target = torch.randn(batch, tokens, dim)
    predicted = target + 0.05 * torch.randn(batch, tokens, dim)
    adjacent_swap = target.clone()
    adjacent_swap[:, 1], adjacent_swap[:, 2] = adjacent_swap[:, 2].clone(), adjacent_swap[:, 1].clone()
    rotation = target.roll(shifts=-1, dims=1)
    reverse = torch.flip(target, dims=[1])
    negative = torch.stack([adjacent_swap, rotation, reverse], dim=1)
    self_forced = predicted + 0.1 * torch.randn(batch, tokens, dim)

    loss_fn = ROTAlignmentLoss(
        ROTAlignmentConfig(
            set_alignment_weight=0.25,
            rollout_alignment_weight=0.2,
            rollout=RolloutAlignmentConfig(warmup_steps=0, ramp_steps=10),
        )
    )
    # Stand-in for a future content-only branch; do not derive this by
    # clone/detach/mean-centering the ordered token stream.
    content_target = torch.randn(batch, tokens, dim // 2)
    content_predicted = content_target + 0.05 * torch.randn_like(content_target)
    output = loss_fn(
        predicted,
        target,
        negative_tokens=negative,
        negative_ranks=torch.tensor([1.0, 2.0, 3.0]),
        set_predicted_tokens=content_predicted,
        set_target_tokens=content_target,
        rollout_tokens=self_forced,
        rollout_target_tokens=target,
        step=5,
    )
    for key, value in output.metrics().items():
        print(f"{key}: {value:.6f}")

    print()
    print("order_margin calibration (neither mode is a certified bound -- see docstring):")
    for rot_tokens in (tokens, 32, 64):
        random_estimate = estimate_order_gap_scale(rot_tokens, trials=128, mode="random")
        optimized_estimate = estimate_order_gap_scale(
            rot_tokens, mode="optimized", optimize_steps=100, optimize_restarts=2
        )
        flag = "" if optimized_estimate >= loss_fn.config.order_margin else "  [below default order_margin]"
        print(
            f"  tokens={rot_tokens:3d}  random~{random_estimate:.4f}  "
            f"optimized~{optimized_estimate:.4f}{flag}"
        )
    print(
        "This toy example uses tokens=4, where the default margin is easy to "
        "satisfy under either estimate. RoT's real latent-token counts (32/64) "
        "are much longer, so the same margin is worth rechecking there -- see "
        "the docstring on `hierarchical_preference_loss` and docs/HANDOFF.md. "
        "The 'random' estimate is a typical-case average over unstructured "
        "embeddings, not a ceiling; 'optimized' searches for token geometries "
        "that make the gap larger, which is why it reads noticeably higher."
    )


if __name__ == "__main__":
    main()
