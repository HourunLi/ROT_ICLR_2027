# ROT_ICLR_2027

Research scaffold for extending **Render-of-Thought (RoT)** with temporal order
supervision, set-level visual-token distribution alignment, and a
teacher-forcing-to-self-forcing curriculum.

The baseline is [TencentBAC/RoT](https://github.com/TencentBAC/RoT), whose core
idea is to render textual chain-of-thought into images, encode those images with
a vision encoder, and train language-model hidden states to align with the
visual latent space. This repository contains the proposed research deltas as a
small, testable package that can be plugged into the official RoT training code.

## Idea

RoT gives a compact visual latent target for reasoning, but a pointwise
alignment loss can miss two important failure modes:

1. **Logical order inversion**: if rendered reasoning images or frame-like
visual tokens are shuffled, the content is similar but the reasoning is wrong.
   We add VideoComp-style temporal corruptions and a triplet ranking loss so
   the correct order is closer than reversed, rotated, or adjacent-swapped
   negatives.
2. **Point-to-point overconstraint**: one token does not always correspond to
   one rendered visual atom. We add set-level alignment with MMD so generated
   token distributions match rendered reasoning-token distributions.
3. **Accumulated autoregressive bias**: teacher forcing hides rollout drift. We
   add a self-forcing curriculum that starts from teacher-forced training and
   gradually increases loss on self-generated tokens, weighted by the distance
   between generated and ground-truth tokens.

## What Is Implemented

- `rot_extensions/negative_sampling.py`: creates order-disrupted negative CoT
  samples from RoT-style `question/cot/answer` JSONL.
- `rot_extensions/losses.py`: composite loss with point alignment, triplet
  order ranking, MMD distribution alignment, and self-forcing correction.
- `rot_extensions/self_forcing.py`: smooth self-forcing schedule and token
  distance weights.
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
    self_forced_tokens=rollout_tokens,
    teacher_forced_tokens=teacher_tokens,
    step=global_step,
)
loss = output.total
```

Smoke test, once PyTorch is available:

```bash
python examples/smoke_alignment.py
```

Basic tests that do not require PyTorch:

```bash
python -m pytest tests/test_negative_sampling.py tests/test_self_forcing.py
```

## Reusable Paper Code Survey

- RoT: official code is usable as the baseline:
  [TencentBAC/RoT](https://github.com/TencentBAC/RoT). It provides
  `models/loss.py`, `models/cot_compressor_v2.py`, `scripts/train.py`, stage
  configs, rendering, and evaluation scripts.
- VideoComp: public repository is a benchmark/data release:
  [google-deepmind/video_comp](https://github.com/google-deepmind/video_comp).
  It is most useful for negative construction patterns and evaluation
  philosophy: temporal reordering, action replacement, and segment mismatch.
- Self-Forcing: official code is available:
  [guandeh17/Self-Forcing](https://github.com/guandeh17/Self-Forcing). The
  useful abstraction here is rollout during training plus a curriculum from
  teacher forcing to self forcing.
- MoFlow-IMLE: official code is available:
  [DSL-Lab/MoFlow](https://github.com/DSL-Lab/MoFlow). The direct domain is
  human trajectory forecasting, but the relevant transplant is distributional
  multi-sample/student alignment; this repo implements the RoT analogue with
  MMD over visual-reasoning token sets.

## Integration Notes

The current repo is intentionally not a full fork of RoT. The recommended next
step is to vendor or subtree the official RoT baseline, then wire this package
into:

- `models/loss.py`: add `ROTAlignmentLoss` to the existing stable vision loss.
- `scripts/train.py`: carry positive and negative rendered embeddings in each
  batch and log `output.metrics()`.
- stage 1: enable point + triplet + MMD losses while the LLM is frozen.
- stage 2: enable the self-forcing term during autoregressive rollout.

See `docs/HANDOFF.md` for the fuller research/engineering handoff.
