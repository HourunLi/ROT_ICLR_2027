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
   rendered reasoning images/steps. Use metric learning, especially triplet
   loss, inspired by VideoComp temporal/compositional alignment.
2. Point-to-point alignment may be too strict. Generate multiple latent tokens
   and align the overall generated-token distribution with the rendered visual
   target-token distribution. This repo starts with MMD as the set-level
   alignment loss.
3. Autoregressive generation accumulates bias. Start with teacher forcing and
   gradually transition to self forcing. Weight correction loss by the distance
   between generated tokens and ground-truth/teacher-forced tokens; raise the
   global self-forcing weight over training.

## Implemented Files

- `rot_extensions/config.py`: dataclass configs for loss weights and
  self-forcing schedule.
- `rot_extensions/negative_sampling.py`: `RotSample`,
  `make_order_negatives`, and JSON mapping helpers.
- `rot_extensions/losses.py`: `ROTAlignmentLoss` with point alignment,
  triplet order loss, MMD, and self-forcing correction.
- `rot_extensions/self_forcing.py`: curriculum scheduler and token distance
  weighting.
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
  negatives only; action/segment negatives are a natural next extension if
  step labels or video spans exist.

Self-Forcing:

- PDF points to `https://self-forcing.github.io/`.
- Official repo checked: `https://github.com/guandeh17/Self-Forcing`.
- Best use: training principle, not direct code copy: simulate inference-time
  autoregressive rollout during training, then blend it into the loss with a
  schedule.

MoFlow-IMLE:

- PDF points to `https://moflow-imle.github.io/`.
- Official repo checked: `https://github.com/DSL-Lab/MoFlow`.
- Best use: distribution/multi-sample alignment idea. Direct code targets
  trajectory forecasting; for RoT, MMD over generated visual-reasoning token
  sets is a cleaner transplant than importing trajectory modules.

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
   negatives. `negative_tokens` can be shaped `[batch, negatives, tokens, dim]`.
5. In stage 2, run a short self-generated rollout. Pass the rollout hidden
   tokens as `self_forced_tokens` and the teacher-forced hidden tokens as
   `teacher_forced_tokens`. Set `self_forcing_weight > 0`.
6. Log `loss_out.metrics()` to watch the balance of point, triplet, MMD, and
   self-forcing terms.

## Near-Term TODOs

- Add a collator that explicitly returns anchor/positive/negative groups after
  RoT rendering and vision encoding.
- Add a minimal trainer adapter for official RoT `scripts/train.py`.
- Add action-word replacement and segment-mismatch negatives when the dataset
  has structured step/action annotations.
- Run a small ablation:
  `RoT`, `RoT + triplet`, `RoT + triplet + MMD`, and full
  `RoT + triplet + MMD + self-forcing`.
- Evaluate both final answer accuracy and order-disruption accuracy.

## Design Rationale

The extension is tensor-level and model-agnostic on purpose. It should work with
the current RoT Qwen3-VL/DeepSeek-OCR setup, but it can also survive a later
backbone swap. The only hard contract is:

- positives and negatives are rendered/encoded into token tensors;
- generated reasoning tokens are shaped `[batch, tokens, dim]`;
- negatives are either `[batch, tokens, dim]` or
  `[batch, negatives, tokens, dim]`.

That leaves the expensive baseline code free to evolve while the research idea
stays cleanly testable.
