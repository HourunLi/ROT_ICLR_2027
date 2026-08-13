# ROT ICLR 2027 Handoff

This file is for a zero-context human or AI agent picking up the project.

## Current State

The GitHub repository initially contained only `README.md`. I inspected the
paper PDFs supplied by the user and checked public code repositories. Instead
of copying an entire external baseline, this repo now contains a focused,
testable extension layer under `rot_extensions/` plus docs and a data-prep CLI.

The baseline to build on is official Render-of-Thought:
`https://github.com/TencentBAC/RoT`.

## User's Research Direction

Baseline: **Render-of-Thought: Rendering Textual Chain-of-Thought as Images for
Visual Latent Reasoning**.

Proposed additions:

1. Logical order matters. Construct negative samples by changing the order of
   rendered reasoning images/steps. Use VideoComp-style hierarchical pairwise
   preference, not flat triplet: positive > mild negative > severe negative.
2. Point-to-point alignment may be too strict. Generate multiple latent tokens
   and align each sample's generated-token set with its own rendered visual
   target-token set. This repo now defaults to Chamfer token coverage and keeps
   per-sample MMD as an option.
3. Autoregressive generation accumulates bias. The earlier TF-to-SF wording was
   misleading. The Self-Forcing paper replaces teacher-forced frame-wise
   matching with inference-like rollout plus holistic distributional objectives.
   This repo therefore exposes only a rollout-level alignment hook; it does not
   implement the paper's DMD/SiD/GAN losses.

## Implemented Files

- `rot_extensions/config.py`: dataclass configs for loss weights and
  rollout-alignment schedule.
- `rot_extensions/negative_sampling.py`: `RotSample`,
  `make_order_negatives`, severity/rank metadata, and JSON mapping helpers.
- `rot_extensions/losses.py`: `ROTAlignmentLoss` with point alignment,
  hierarchical preference loss, per-sample Chamfer/MMD, and rollout alignment.
- `rot_extensions/self_forcing.py`: rollout scheduler plus diagnostic drift
  helper. `SelfForcing*` names remain only as compatibility aliases.
- `scripts/prepare_order_negatives.py`: expands JSONL data with order
  negatives.
- `configs/rot_alignment.yaml`: default experimental weights.
- `examples/smoke_alignment.py`: tiny PyTorch usage example.
- `tests/`: unit tests for non-PyTorch logic.

## Paper And Code Survey

RoT:

- PDF includes the code URL `https://github.com/TencentBAC/RoT`.
- Official repo has `models/cot_compressor_v2.py`, `models/loss.py`,
  `models/text_to_image.py`, `models/ocr_wrapper.py`, `scripts/train.py`,
  `scripts/evaluate.py`, and stage configs.
- Best use: primary baseline and eventual training/eval host.

VideoComp:

- The paper motivates fine-grained temporal/compositional alignment.
- Public repo checked: `https://github.com/google-deepmind/video_comp`.
- Repo is benchmark/data oriented, not a full model-training framework.
- Best use: negative categories and evaluation: temporal reordering, action
  replacement, segment mismatch. This project currently implements order
  negatives only and stores severity ranks; action/segment negatives are a
  natural next extension if step labels or video spans exist.

Self-Forcing:

- PDF points to `https://self-forcing.github.io/`.
- Official repo checked: `https://github.com/guandeh17/Self-Forcing`.
- Best use: training principle, not direct code copy: simulate inference-time
  autoregressive rollout during training and apply holistic distributional
  losses. Do not reintroduce index-wise teacher-forcing correction and call it
  Self-Forcing.

MoFlow-IMLE:

- PDF points to `https://moflow-imle.github.io/`.
- Official repo checked: `https://github.com/DSL-Lab/MoFlow`.
- Best use: nearest-neighbor set coverage under a fixed context. Direct code
  targets trajectory forecasting; for RoT, per-sample Chamfer over
  visual-reasoning token sets is a cleaner transplant than importing trajectory
  modules. Per-sample MMD remains available, but batch-pooled MMD should not be
  used.

## How To Wire Into Official RoT

1. Bring in the official RoT code as a subtree, fork, or dependency.
2. In stage 1, after the model emits predicted latent reasoning tokens and the
   vision encoder emits rendered target tokens, call:

```python
from rot_extensions import ROTAlignmentConfig, ROTAlignmentLoss

loss_fn = ROTAlignmentLoss(ROTAlignmentConfig())
loss_out = loss_fn(
    predicted_tokens,
    positive_tokens,
    negative_tokens=negative_tokens,
    negative_ranks=negative_ranks,
    set_predicted_tokens=content_predicted_tokens,
    set_target_tokens=content_target_tokens,
    step=global_step,
)
loss = loss_out.total
```

3. In the dataset/preprocess step, generate negative samples:

```bash
python scripts/prepare_order_negatives.py \
  --input data/GSM8k-Aug-NL/train.jsonl \
  --output data/GSM8k-Aug-NL/train_order_negatives.jsonl
```

4. Ensure the collator groups each anchor with its positive and generated
   negatives. `negative_tokens` can be shaped `[batch, negatives, tokens, dim]`
   and `negative_ranks` should be `[batch, negatives]`.
5. Feed content-only or position-stripped token views into `set_predicted_tokens`
   and `set_target_tokens`. Keep positional/order information for the preference
   loss.
6. In stage 2, only enable `rollout_alignment_weight` after the architecture has
   a real self-generated rollout. Pass `rollout_tokens` and a detached
   `rollout_target_tokens` distribution/sequence target. Avoid scheduled
   sampling-style index-wise correction.
7. Log `loss_out.metrics()` to watch the balance of point, preference,
   set-alignment, and rollout terms.

## Near-Term TODOs

- Add a collator that explicitly returns anchor/positive/negative groups after
  RoT rendering and vision encoding.
- Add a minimal trainer adapter for official RoT `scripts/train.py`.
- Add action-word replacement and segment-mismatch negatives when the dataset
  has structured step/action annotations.
- Decide whether the set-alignment view should be produced by a learned
  content projection, by dropping positional channels, or by a separate token
  head.
- Design a true Self-Forcing-inspired RoT stage only if full rollout sequences
  and holistic distributional supervision are available.
- Run a small ablation:
  `RoT`, `RoT + hierarchical preference`, `RoT + preference + Chamfer`, and
  `RoT + preference + Chamfer + rollout`.
- Evaluate both final answer accuracy and order-disruption accuracy.

## Design Rationale

The extension is tensor-level and model-agnostic on purpose. It should work with
the current RoT Qwen3-VL/DeepSeek-OCR setup, but it can also survive a later
backbone swap. The only hard contract is:

- positives and negatives are rendered/encoded into token tensors;
- negative severity survives tensorization as `negative_ranks`;
- generated reasoning tokens are shaped `[batch, tokens, dim]`;
- negatives are either `[batch, tokens, dim]` or
  `[batch, negatives, tokens, dim]`.

That leaves the expensive baseline code free to evolve while the research idea
stays cleanly testable.
