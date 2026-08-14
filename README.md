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
   negatives outrank more severe negatives. The composite loss requires
   `negative_ranks` for multi-negative hierarchy training, so missing rank
   labels fail loudly instead of silently falling back to flat triplets.
   The `order_margin`/`hierarchy_margin` thresholds are compared against a
   similarity gap that is *averaged over the token sequence*, so the *typical*
   gap a single localized corruption (e.g. one adjacent swap) produces under
   unstructured token geometry shrinks roughly as O(1/tokens). At RoT's real
   latent-token counts (32 or 64), the library defaults are far out of scale
   with this typical-case estimate — call `estimate_order_gap_scale(...)` at
   your real token count before trusting the defaults (see Known Limitations
   below; that helper is a scale check, not a feasibility proof in either
   direction).
2. **Point-to-point overconstraint**: one token does not always correspond to
   one rendered visual atom. We add per-sample set alignment, implemented as
   bidirectional Chamfer token coverage with MMD as an option. This term is
   disabled by default and requires explicit content-only or position-stripped
   token views when enabled, because both Chamfer and MMD are permutation
   invariant and should not supervise the ordered stream used by the preference
   loss. Identity, cloning, detaching, and any invertible per-feature
   (diagonal) affine transform of the ordered stream (uniform rescaling and
   mean-centering included) are rejected as fake content views, because all
   of them can be inverted per token and therefore leak full order information
   back into a loss that is supposed to be permutation invariant. This check
   has a narrower, deliberately scoped blind spot — see Known Limitations.
3. **Accumulated autoregressive bias**: the current code does not claim to
   implement the Self-Forcing paper's DMD/SiD/GAN objective. Instead it exposes
   a rollout-level alignment hook that compares full self-generated token
   rollouts holistically. This avoids the earlier, flawed distance-weighted
   index-wise regression back to teacher-forced tokens.

## Known Limitations / Open Questions

These are not implementation bugs so much as things the code cannot decide
for you. Read this before turning on `set_alignment_weight` or trusting the
default margins in a real training run.

- **The content-view guard is a narrow lint, not a proof, and its scope is
  deliberately limited.** `_reject_ordered_view_leakage` only catches views
  reconstructible from the ordered stream through an *invertible, per-feature
  (diagonal)* affine map. It does **not** catch a fixed channel permutation or
  other invertible linear mixing across feature channels (e.g. `ordered @ Q`
  for an orthogonal `Q`) — those are just as order-preserving, but detecting
  them in general requires fitting a full `dim x dim` matrix per sample, and
  at RoT's real scale (tokens far fewer than the hidden dimension) that fit is
  underdetermined and reconstructs *any* same-shape tensor to near-zero
  residual, so attempting it would reject every content view unconditionally.
  It also will not (and should not) flag a genuinely degenerate view — e.g. a
  single content vector broadcast to every token slot — because a
  representation that does not vary across token positions cannot encode
  which position produced which row in the first place; the guard requires
  the fitted affine map to be invertible (`scale` bounded away from zero)
  before treating it as a leak. None of this proves a distinct, non-affine
  (e.g. learned) view has actually discarded positional information — no
  static tensor-pair inspection can decide that in general. Whether a
  "content-only" view genuinely forgot token order is an architecture-level
  property to validate empirically (e.g. the order-disruption ablation in
  Near-Term TODOs), not something this library can certify for you.
- **Set-level alignment may be in tension with the very problem idea 1 is
  solving, for this specific domain.** MoFlow's IMLE motivation is that K
  *independent, genuinely exchangeable* stochastic hypotheses of a scene
  should be compared as a set. RoT's K latent tokens are not exchangeable in
  that sense — they are steps in a *sequential* reasoning chain, and a
  shuffled chain is exactly the failure mode idea 1 targets because
  locally-plausible steps in the wrong order still look individually valid.
  A permutation-invariant set loss, by construction, cannot penalize that.
  Keep `set_alignment_weight=0.0` (the default) unless you have concrete
  evidence — e.g. an ablation showing order-disruption accuracy does not
  regress — that set alignment on your specific content view is not
  reintroducing the order-blindness idea 1 was added to fix.
- **Margin calibration is a scale check, not a feasibility proof.** See
  `estimate_order_gap_scale` and the `hierarchical_preference_loss` docstring.
  Its `mode="random"` (cheap) estimate is a *typical-case average* over
  unstructured Gaussian token geometry, not a supremum: at `tokens=32` it
  reads ~0.08, but a short gradient-ascent search (`mode="optimized"`)
  reliably finds token geometries reaching ~0.16 — almost double. Neither
  number is a certified bound; a trained model's actual token geometry need
  not resemble either probe. Treat both as sanity checks: margins that look
  reasonable against this repo's 4-8 token unit tests can be far out of scale
  with RoT's real 32-64 token count, which is worth knowing before spending a
  training run on it, but a low estimate is evidence to investigate, not
  proof that a margin is mathematically unreachable.

## What Is Implemented

- `rot_extensions/negative_sampling.py`: creates order-disrupted negative CoT
  samples from RoT-style `question/cot/answer` JSONL while preserving
  `corruption_family`, `severity`, and `preference_rank`; includes helpers to
  tensorize rank metadata for the loss.
- `rot_extensions/losses.py`: composite loss with point alignment,
  hierarchical order preference, explicit content-view Chamfer/MMD set
  alignment, and rollout-level holistic alignment. Also exposes
  `estimate_order_gap_scale`, a calibration helper (random-sampling or
  gradient-ascent-optimized) for sanity-checking `order_margin`/
  `hierarchy_margin` against a given token count -- see its docstring for why
  neither mode is a certified bound.
- `rot_extensions/self_forcing.py`: rollout-alignment scheduler and diagnostic
  drift helpers. The legacy `SelfForcing*` names are compatibility aliases.
- `scripts/prepare_order_negatives.py`: CLI to expand JSONL data with order
  negatives before rendering/encoding.
- `configs/rot_alignment.yaml`: default loss and curriculum weights.
- `docs/HANDOFF.md`: zero-context handoff for humans and AI agents.
- `rot_baseline/`: a vendored snapshot of the official RoT training code (see
  `rot_baseline/VENDOR.md` for provenance/commit), used as the concrete
  integration target for the two items below.
- `rot_baseline/scripts/fsdp_utils.py` + `--strategy fsdp` on
  `rot_baseline/scripts/train.py`: an additive FSDP2
  (`torch.distributed.fsdp.fully_shard`, torch>=2.4) trainer adapter, alongside
  the existing DeepSpeed path (unchanged, still the default). This is **Phase
  1 only**: it gets multi-GPU training running with RoT's existing loss.
  Wiring `rot_extensions`' losses into `rot_baseline`'s training loop is Phase
  2 and has not started. See "Integration Notes" below and
  `docs/HANDOFF.md` for what has and has not been validated.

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
from rot_extensions import ROTAlignmentConfig, ROTAlignmentLoss, negative_rank_tensor

loss_fn = ROTAlignmentLoss(
    ROTAlignmentConfig(
        set_alignment_weight=0.25,  # enable only with content-only views
    )
)
negative_ranks = negative_rank_tensor(grouped_negative_samples, device=predicted_tokens.device)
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

Before relying on the default `order_margin`/`hierarchy_margin` at your real
token count, sanity-check their scale (this is a calibration aid, not a proof
of feasibility -- see the docstring):

```python
from rot_extensions import estimate_order_gap_scale

tokens = 64  # your real latent-token count
typical = estimate_order_gap_scale(tokens, mode="random")
achievable = estimate_order_gap_scale(tokens, mode="optimized")
print(typical, achievable)  # both well below order_margin is worth investigating before training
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

## FSDP2 Multi-GPU Training (Phase 1, `rot_baseline/`)

RoT's Qwen3-VL-4B-class backbone does not fit comfortably on one GPU, and the
vendored baseline only shipped a DeepSpeed launch path. `rot_baseline/`
now also supports FSDP2 (`torch.distributed.fsdp.fully_shard`, needs
torch>=2.4) as an **additive, opt-in** strategy -- DeepSpeed remains the
default and is untouched:

```bash
cd rot_baseline
NUM_GPUS=4 ./run_train_stage1_fsdp.sh
NUM_GPUS=4 ./run_train_stage2_fsdp.sh --stage1_checkpoint <path>  # see note below
```

or directly:

```bash
torchrun --nproc_per_node=4 scripts/train.py --config configs/stage1_config_qwen3vl_4b.yaml --strategy fsdp
```

This is **Phase 1 only**: it gets multi-GPU training running with RoT's
*existing, unmodified* loss (`models/loss.py`), not `rot_extensions`'.
Wiring `ROTAlignmentLoss` into `rot_baseline`'s per-sample training loop is
Phase 2 and has not started (see `docs/HANDOFF.md`).

**Honesty note:** this has only been logic-tested with single-process
CPU/`gloo` smoke tests (`tests/test_fsdp_utils.py`, 9/9 passing) -- there is
no multi-GPU hardware in this development environment. Real multi-rank
sharding, NCCL collectives at scale, and end-to-end throughput/correctness
have **not** been run. Before trusting a real training run: check the wrap-class
detection log line (`resolve_fsdp_wrap_module_types`'s printed summary)
actually matches your model's real decoder-layer class names, and watch for
OOM at the first `fully_shard` unshard. `full_finetuning: true` checkpoints
under FSDP are saved as a sharded DCP checkpoint directory
(`fsdp_sharded/`), not the HF-format single file `scripts/evaluate.py` /
`scripts/convert_to_safetensors.py` expect -- see
`rot_baseline/scripts/fsdp_utils.py`'s module docstring and
`docs/HANDOFF.md` for the full list of what's validated and what isn't.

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
  set coverage under the same context. This repo offers per-sample Chamfer token
  coverage and per-sample MMD, gated behind explicit content-view inputs.

## Integration Notes

`rot_baseline/` is now a vendored snapshot of the official RoT training code
(see `rot_baseline/VENDOR.md`), and it has an additive FSDP2 multi-GPU trainer
adapter (`--strategy fsdp`, see below). That adapter is **Phase 1**: it runs
RoT's existing (unmodified) loss under FSDP2. `rot_extensions` itself is not
yet wired into `rot_baseline` -- that's Phase 2, and the integration points
below (`models/loss.py`, `scripts/train.py`) still describe *how* to do that
wiring, not something already done:

- `models/loss.py`: add `ROTAlignmentLoss` to the existing stable vision loss.
- `scripts/train.py`: carry positive/negative rendered embeddings plus
  `negative_ranks` in each batch and log `output.metrics()`. Use
  `preference_ranks_from_negatives`, `batch_preference_ranks`, or
  `negative_rank_tensor` to carry `preference_rank` metadata into the tensor
  loss.
- stage 1: enable point + hierarchical preference while the LLM is frozen. Call
  `estimate_order_gap_scale` at the real latent-token count and reconsider
  `order_margin`/`hierarchy_margin` if the defaults are far out of scale there.
  Add content-space set alignment only after the trainer exposes a
  content-only or position-stripped token view, and only after an
  order-disruption ablation shows it does not regress order sensitivity (see
  Known Limitations). Do not use `predicted_tokens.clone()`,
  `predicted_tokens.detach()`, `predicted_tokens * c`, or any other invertible
  per-feature affine transform as that view -- these are rejected at runtime,
  but a fixed channel permutation or other cross-channel linear mixing is not
  (see Known Limitations), so passing the guard is not sufficient evidence the
  view is safe.
- stage 2: use the rollout hook only after deciding how RoT should produce
  full self-generated token sequences; do not treat it as teacher-forcing
  scheduled sampling.

See `docs/HANDOFF.md` for the fuller research/engineering handoff.
