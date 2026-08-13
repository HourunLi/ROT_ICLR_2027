"""Tiny smoke example for the RoT alignment loss.

Run this after installing PyTorch:

    python examples/smoke_alignment.py
"""

from __future__ import annotations

import torch

from rot_extensions import ROTAlignmentConfig, ROTAlignmentLoss, SelfForcingConfig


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
            self_forcing_weight=0.2,
            self_forcing=SelfForcingConfig(warmup_steps=0, ramp_steps=10),
        )
    )
    output = loss_fn(
        predicted,
        target,
        negative_tokens=negative,
        self_forced_tokens=self_forced,
        teacher_forced_tokens=target,
        step=5,
    )
    for key, value in output.metrics().items():
        print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
