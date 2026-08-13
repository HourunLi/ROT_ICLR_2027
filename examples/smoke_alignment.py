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

from rot_extensions import ROTAlignmentConfig, ROTAlignmentLoss, RolloutAlignmentConfig


def main() -> None:
    torch.manual_seed(7)
    batch, negatives, tokens, dim = 2, 3, 4, 8

    target = torch.randn(batch, tokens, dim)
    predicted = target + 0.05 * torch.randn(batch, tokens, dim)
    disrupted = torch.flip(target, dims=[1])
    negative = disrupted[:, None, :, :].expand(batch, negatives, tokens, dim).contiguous()
    self_forced = predicted + 0.1 * torch.randn(batch, tokens, dim)

    loss_fn = ROTAlignmentLoss(
        ROTAlignmentConfig(
            rollout_alignment_weight=0.2,
            rollout=RolloutAlignmentConfig(warmup_steps=0, ramp_steps=10),
        )
    )
    output = loss_fn(
        predicted,
        target,
        negative_tokens=negative,
        negative_ranks=torch.tensor([1.0, 2.0, 3.0]),
        rollout_tokens=self_forced,
        rollout_target_tokens=target,
        step=5,
    )
    for key, value in output.metrics().items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
