# ROT_ICLR_2027

Research scaffold for extending **Render-of-Thought (RoT)** with temporal order
supervision, per-sample set-level token coverage, and rollout-level alignment
hooks.

The baseline is [TencentBAC/RoT](https://github.com/TencentBAC/RoT), whose core
idea is to render textual chain-of-thought into images, encode those images with
a vision encoder, and train language-model hidden states to align with the
visual latent space. This repository contains the proposed research deltas as a
small, testable package that can be plugged into the official RoT training code.

## Idea

RoT gives a compact visual latent target for reasoning, but a pointwise
alignment loss can miss two important failure modes:

1. **Logical order inversion**: if rendered reasoning images or frame-like
   visual tokens are shuffled, the content is similar but the reasoning is
   wrong. We add VideoComp-style temporal corruptions and a hierarchical
   pairwise preference loss: positives outrank all negatives, and milder
   negatives outrank more severe negatives.
2. **Point-to-point overconstraint**: one token does not always correspond to
   one rendered visual atom. We add per-sample set alignment, defaulting to
   bidirectional Chamfer token coverage and retaining MMD as an option. Use this
   on content-only or position-stripped token views so it does not fight the
   order-sensitive preference term.
3. **Accumulated autoregressive bias**: the current code does not claim to
   implement the Self-Forcing paper's DMD/SiD/GAN objective. Instead it exposes
   a rollout-level alignment hook that compares full self-generated token
   rollouts holistically. This avoids the earlier, flawed distance-weighted
   index-wise regression back to teacher-forced tokens.

## What Is Implemented

- `rot_extensions/negative_sampling.py`: creates order-disrupted negative CoT
  samples from RoT-style `question/cot/answer` JSONL while preserving
  `corruption_family`, `severity`, and `preference_rank`.
- `rot_extensions/losses.py`: composite loss with point alignment,
  hierarchical order preference, per-sample Chamfer/MMD set alignment, and
  rollout-level holistic alignment.
- `rot_extensions/self_forcing.py`: rollout-alignment scheduler and diagnostic
  drift helpers. The legacy `SelfForcing*` names are compatibility aliases.
- `scripts/prepare_order_negatives.py`: CLI to expand JSONL data with order
  negatives before rendering/encoding.
- `configs/rot_alignment.yaml`: default loss and curriculum weights.
- `docs/HANDOFF.md`: zero-context handoff for humans and AI agents.

## Quick Start

Install the lightweight package for local development:

```bash
python -m pip install -e ".[test]"
```

Generate positive + negative JSONL from a RoT-style dataset:

```bash
python scripts/prepare_order_negatives.py \
  --input data/train.jsonl \
  --output data/train_order_negatives.jsonl
```

Use the loss from an existing trainer after the model has produced token
embeddings:

```python
from rot_extensions import ROTAlignmentConfig, ROTAlignmentLoss

loss_fn = ROTAlignmentLoss(ROTAlignmentConfig())
output = loss_fn(
    predicted_tokens,
    rendered_positive_tokens,
    negative_tokens=rendered_negative_tokens,
    negative_ranks=negative_ranks,
    set_predicted_tokens=content_predicted_tokens,
    set_target_tokens=content_target_tokens,
    rollout_tokens=rollout_tokens,
    rollout_target_tokens=rollout_target_tokens,
    step=global_step,
)
loss = output.total
```

Smoke test, once PyTorch is available:

```bash
python examples/smoke_alignment.py
```

Run tests. The PyTorch-specific tests skip automatically when PyTorch is not
installed:

```bash
python -m pytest
```

## Reusable Paper Code Survey

- RoT: official code is usable as the baseline:
  [TencentBAC/RoT](https://github.com/TencentBAC/RoT). It provides
  `models/loss.py`, `models/cot_compressor_v2.py`, `scripts/train.py`, stage
  configs, rendering, and evaluation scripts.
- VideoComp: public repository is a benchmark/data release:
  [google-deepmind/video_comp](https://github.com/google-deepmind/video_comp).
  It is most useful for negative construction patterns and evaluation
  philosophy: temporal reordering, action replacement, segment mismatch, and
  hierarchical pairwise preferences over disruption severity.
- Self-Forcing: official code is available:
  [guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing). The
  useful lesson is to train on inference-like autoregressive rollouts with
  holistic distributional objectives. This repo does not implement its
  diffusion-specific DMD/SiD/GAN losses.
- MoFlow-IMLE: official code is available:
  [DSL-Lab/MoFlow](https://github.com/DSL-Lab/MoFlow). The direct domain is
  human trajectory forecasting, but the relevant transplant is nearest-neighbor
  set coverage under the same context. This repo defaults to per-sample Chamfer
  token coverage and keeps per-sample MMD as an alternative.

## Integration Notes

The current repo is intentionally not a full fork of RoT. The recommended next
step is to vendor or subtree the official RoT baseline, then wire this package
into:

- `models/loss.py`: add `ROTAlignmentLoss` to the existing stable vision loss.
- `scripts/train.py`: carry positive/negative rendered embeddings plus
  `negative_ranks` in each batch and log `output.metrics()`.
- stage 1: enable point + hierarchical preference + content-space set alignment
  while the LLM is frozen.
- stage 2: use the rollout hook only after deciding how RoT should produce
  full self-generated token sequences; do not treat it as teacher-forcing
  scheduled sampling.

See `docs/HANDOFF.md` for the fuller research/engineering handoff.
