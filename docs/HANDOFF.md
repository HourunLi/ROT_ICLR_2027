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
   The implementation treats missing `negative_ranks` as an error when
   hierarchy training is enabled, rather than silently dropping the hierarchy
   term. `order_margin`/`hierarchy_margin` are compared against a similarity
   gap averaged over the token sequence, so the *typical* achievable value
   under unstructured token geometry shrinks roughly as O(1/tokens) for a
   localized corruption like one adjacent swap. Call
   `estimate_order_gap_scale(tokens, mode="optimized")` before trusting the
   library defaults at RoT's real 32-64 token scale; they were only validated
   against 4-8 token unit tests and are far out of scale at 32-64 tokens for
   adjacent-swap negatives (see the "not a certified bound" caveat under
   "Open Research Questions" -- this is a scale check, not a proof of
   infeasibility).
2. Point-to-point alignment may be too strict. Generate multiple latent tokens
   and align each sample's generated-token set with its own rendered visual
   target-token set. This repo implements Chamfer token coverage and per-sample
   MMD, but the stage-1 set term is disabled by default and requires explicit
   content-only/position-stripped views when enabled. Chamfer and MMD are both
   permutation-invariant; feeding the ordered RoT stream directly would still
   conflict with the order-sensitive preference objective. Identity,
   clone/detach, and any invertible per-feature (diagonal) affine transform
   (uniform rescaling and mean-centering included) are explicitly rejected as
   invalid fake content views, because all of them can be inverted per token
   and therefore leak full order information. This is a runtime lint over a
   narrow, explicitly scoped class of accidental reuses -- it does not catch
   cross-channel invertible mixing (e.g. a fixed channel permutation) and does
   not flag genuinely degenerate (non-invertible) views -- not a proof of
   permutation invariance for an arbitrary distinct view. See "Open Research
   Questions" below for why full coverage is not fully decidable from a static
   tensor pair, and why set-level alignment may be in tension with idea 1 for
   this specific domain.
3. Autoregressive generation accumulates bias. The earlier TF-to-SF wording was
   misleading. The Self-Forcing paper replaces teacher-forced frame-wise
   matching with inference-like rollout plus holistic distributional objectives.
   This repo therefore exposes only a rollout-level alignment hook; it does not
   implement the paper's DMD/SiD/GAN losses.

## Open Research Questions (Not Implementation Bugs)

These cannot be resolved by more runtime checks; they need an architecture
decision and/or an ablation result from whoever wires this into official RoT.

- **Is a permutation-invariant set loss even appropriate for reasoning-step
  tokens?** MoFlow's IMLE motivation is K *independent, exchangeable*
  stochastic hypotheses of one scene. RoT's K latent tokens are steps in a
  *sequential* reasoning chain -- not exchangeable in that sense. A shuffled
  chain is exactly the failure mode idea 1 targets, precisely because
  individually-plausible steps in the wrong order still look locally valid; a
  set-level loss cannot see that by construction. Do not enable
  `set_alignment_weight` without an ablation confirming order-disruption
  accuracy does not regress.
- **What would a genuine content-only/position-stripped view even look like
  here?** `_reject_ordered_view_leakage` (`rot_extensions/losses.py`) only
  rejects views reconstructible from the ordered stream via an *invertible,
  per-feature (diagonal)* affine map -- it cannot certify that a distinct,
  non-affine (e.g. learned) view has actually discarded positional
  information, and it deliberately does not attempt to catch cross-channel
  invertible mixing (a fixed channel permutation or orthogonal matrix applied
  identically to every token is just as order-preserving as a diagonal
  affine map, but at RoT's real scale -- tokens far fewer than the hidden
  dimension -- a general linear-mixing fit is underdetermined and would
  reconstruct *any* same-shape tensor, including a genuinely independent one,
  making that check actively counterproductive rather than merely
  incomplete). None of this is a gap we can close with more numerical
  heuristics: whether a projection head has forgotten "which position
  produced this row" is a property of how it was trained/architected, not of
  its output values in isolation.
- **`estimate_order_gap_scale` is a scale check, not a feasibility proof, in
  either mode.** `mode="random"` averages the gap over random Gaussian token
  sequences -- a typical-case estimate assuming unstructured geometry.
  `mode="optimized"` runs gradient ascent to search for token geometries that
  maximize the gap, which is a substantially tighter estimate but still not a
  certified supremum (finite search budget, non-convex landscape). At
  `tokens=32`, `mode="random"` reads ~0.08 while `mode="optimized"` reliably
  finds ~0.16 -- almost 2x higher -- which is exactly why the random-mode
  number must never be described as a "ceiling" or used to claim a margin is
  "mathematically unreachable" (an earlier version of this helper did exactly
  that; see Audit History, Round 5).

## Implemented Files

- `rot_extensions/__init__.py`: eagerly re-exports `.config` and
  `.negative_sampling` (both torch-free), and lazily resolves `.losses`/
  `.self_forcing` exports via module `__getattr__` (PEP 562) on first access.
  `import rot_extensions` and `from rot_extensions.negative_sampling import
  ...` never import torch as a side effect; accessing a torch-dependent name
  like `rot_extensions.ROTAlignmentLoss` does, on first access only.
- `rot_extensions/config.py`: dataclass configs for loss weights,
  explicitness guards, and rollout-alignment schedule.
- `rot_extensions/negative_sampling.py`: `RotSample`,
  `make_order_negatives`, severity/rank metadata, JSON mapping helpers, and
  rank tensorization helpers for collators. No torch dependency.
- `rot_extensions/losses.py`: `ROTAlignmentLoss` with point alignment,
  hierarchical preference loss, explicit content-view Chamfer/MMD, rollout
  alignment, and `estimate_order_gap_scale` (`mode="random"` or
  `"optimized"`) for margin calibration -- neither mode is a certified bound,
  see its docstring. MMD's kernel matrices are computed with one batched
  `torch.cdist` call instead of a per-sample Python loop (bandwidth
  resolution stays a small per-sample loop since it needs a ragged,
  per-sample median that does not vectorize cleanly).
- `rot_extensions/self_forcing.py`: rollout scheduler plus diagnostic drift
  helper. `SelfForcing*` names remain only as compatibility aliases.
- `scripts/prepare_order_negatives.py`: expands JSONL data with order
  negatives. Torch-free (imports only `rot_extensions.negative_sampling`).
- `configs/rot_alignment.yaml`: default experimental weights.
- `examples/smoke_alignment.py`: tiny PyTorch usage example.
- `tests/`: unit tests for sampling plus PyTorch loss/scheduler behavior, and
  `tests/test_lazy_imports.py` for the torch-laziness contract above.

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
from rot_extensions import ROTAlignmentConfig, ROTAlignmentLoss, negative_rank_tensor

loss_fn = ROTAlignmentLoss(ROTAlignmentConfig())
negative_ranks = negative_rank_tensor(grouped_negative_samples, device=predicted_tokens.device)
loss_out = loss_fn(
    predicted_tokens,
    positive_tokens,
    negative_tokens=negative_tokens,
    negative_ranks=negative_ranks,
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
   and `negative_ranks` should be `[batch, negatives]`. Use
   `preference_ranks_from_negatives`, `batch_preference_ranks`, or
   `negative_rank_tensor` after grouping negatives; do not rely on the loss to
   infer ranks from tensor order.
5. Leave `set_alignment_weight=0.0` until the model/trainer exposes a real
   content-only or position-stripped view, *and* an order-disruption ablation
   confirms enabling it does not regress order sensitivity (see "Open Research
   Questions"). Once it exists, feed that view into `set_predicted_tokens` and
   `set_target_tokens`. Keep positional/order information for the preference
   loss. The code rejects identity, clone/detach, and any invertible
   per-feature affine transform (uniform rescaling and mean-centering
   included), but it does not catch a fixed channel permutation or other
   cross-channel invertible mixing, and it cannot prove semantic position
   stripping for arbitrary non-affine learned views; passing the guard is
   necessary but not sufficient evidence the view is safe, and the real
   contract remains to validate by ablation.
6. In stage 2, only enable `rollout_alignment_weight` after the architecture has
   a real self-generated rollout. Pass `rollout_tokens` and a detached
   `rollout_target_tokens` distribution/sequence target. Avoid scheduled
   sampling-style index-wise correction.
7. Log `loss_out.metrics()` to watch the balance of point, preference,
   set-alignment, and rollout terms.
8. Before trusting `order_margin`/`hierarchy_margin` at your real token count,
   run `estimate_order_gap_scale(tokens=<your real count>, mode="optimized")`
   and treat a margin well above the estimate as a signal to investigate, not
   proof of infeasibility (see "Open Research Questions"). If it turns out to
   be infeasible, `loss/preference` will plateau at a non-zero floor for
   adjacent-swap negatives regardless of model quality, which can look like a
   training failure when it is really a scale/margin mismatch.

## Near-Term TODOs

- Add a collator that explicitly returns anchor/positive/negative groups after
  RoT rendering and vision encoding, including `negative_rank_tensor(...)`.
- Add a minimal trainer adapter for official RoT `scripts/train.py`.
- Add action-word replacement and segment-mismatch negatives when the dataset
  has structured step/action annotations. Segment-mismatch negatives may be
  variable-length; pad/mask support must be added before feeding them to the
  current order-aware preference loss.
- Decide whether the set-alignment view should be produced by a learned
  content projection, by dropping positional channels, or by a separate token
  head. Until then, keep stage-1 set alignment disabled. Do not document any
  per-token affine transform (mean-centering, rescaling, ...) of the ordered
  stream as a content-only construction -- `_reject_ordered_view_leakage` will
  reject it, and even if it did not, it would not actually strip order info.
- Design a true Self-Forcing-inspired RoT stage only if full rollout sequences
  and holistic distributional supervision are available.
- Run a small ablation:
  `RoT`, `RoT + hierarchical preference`, `RoT + preference + Chamfer`, and
  `RoT + preference + Chamfer + rollout`. Include order-disruption accuracy in
  every arm, not just final-answer accuracy -- this is the ablation that
  would tell us whether set alignment is safe to enable (see "Open Research
  Questions").
- Sweep `preference_transition_weight`; higher values emphasize order
  transitions and reduce overlap with the pointwise alignment term.
- Run `estimate_order_gap_scale` (both modes) at the real latent-token count
  (32 and 64, per the RoT paper's GSM8k-Aug/MATH configurations) and pick
  `order_margin`/`hierarchy_margin` accordingly, rather than reusing the
  library defaults tuned only against short unit tests.
- If cross-channel content-view bypasses (channel permutation, orthogonal
  mixing) turn out to matter in practice, revisit whether a full linear-fit
  detector is worth it at your actual tokens-vs-dim ratio -- it is
  underdetermined (and therefore useless) whenever tokens < dim, which is
  RoT's normal regime, so it is not implemented here (see Open Research
  Questions).
- Evaluate both final answer accuracy and order-disruption accuracy.

## Audit History

This package has been through several rounds of adversarial code audit
(static reading, empirical scripts run against the actual tensors, and full
test-suite execution). Findings and fixes, newest first, for whoever picks
this up next:

- **Round 7:** Three more issues from an external review of round 6's code,
  all reproduced before fixing:
  - `rot_extensions/__init__.py` eagerly imported `.losses` (torch-dependent)
    at module load, so Python's requirement to run a package's `__init__.py`
    before any of its submodules meant even `from
    rot_extensions.negative_sampling import RotSample` -- a module with zero
    torch dependency -- forced a `torch` import. This broke the round-6
    subprocess-based `sample_id` reproducibility test in sandboxed
    environments where torch is installed but fails to initialize (an OMP
    shared-memory error observed during review), since that failure isn't a
    `ModuleNotFoundError` and isn't caught by the existing `try/except
    ModuleNotFoundError` guards. Fixed by making `.losses`/`.self_forcing`
    exports lazy via module `__getattr__` (PEP 562); `.config` and
    `.negative_sampling` (both torch-free) stay eager.
  - `RotSample.from_mapping` used `item.get("id", item.get("sample_id",
    ""))`. `dict.get(key, default)` only substitutes `default` when `key` is
    *absent*, not when its value is `None` -- so `{"id": None, "sample_id":
    "sid"}` (a realistic shape for partially-annotated data) resolved to the
    literal string `"None"` and silently discarded the valid `sample_id`,
    with every such record colliding on the same `"None"` id. Fixed with
    `_first_usable_id`, which checks `id` then `sample_id` in order and skips
    any candidate that is `None` or empty (a falsy-but-real id like `0` is
    correctly kept).
  - `NegativeSampleConfig.__post_init__` (added in round 6) only checked
    `< 0`, not that the count fields were actually `int`.
    `max_negatives_per_sample=2.5` silently produced 3 negatives (the `>=`
    comparison against `len(negatives)` still "works" with fractional
    semantics nobody asked for); `max_adjacent_swaps_per_sample=2.5` crashed
    downstream in `_spread_indices` (`range()` requires an `int`). Fixed with
    `_require_non_negative_int`, which also rejects `bool` despite it being
    an `int` subclass in Python, since a boolean value here is almost
    certainly a mistake.
- **Round 6:** Five smaller, independent issues from an external review of
  round 5's code, all reproduced before fixing:
  - `forward()` called `F.smooth_l1_loss(predicted_tokens, positive_tokens)`
    without checking their shapes matched. PyTorch broadcasts silently
    instead of raising, so a `[1, 4, 8]` vs `[2, 4, 8]` mismatch (or any
    other broadcastable-but-wrong shape) trained on a corrupted signal with
    only a warning, easy to miss inside a real trainer. Fixed by validating
    `predicted_tokens.shape == positive_tokens.shape` and rank 3 at the top
    of `forward()`.
  - The affine content-view leakage check normalized the fitted `scale` by
    the view's raw (uncentered) magnitude, which grows with any additive
    offset baked into the view. `view = ordered + 1000` (still fully
    invertible, still leaking full order information) diluted
    `normalized_scale` below the rejection threshold and was let through;
    `view = ordered + 3` was correctly rejected. Fixed by computing both
    magnitudes on the token-axis-centered tensors, which cancel out any
    per-sequence constant exactly.
  - `preference_weight=0.0` still ran `hierarchical_preference_loss`'s strict
    `negative_ranks` validation whenever `negative_tokens` was passed, even
    though the term contributes nothing to `total` at that weight -- blocking
    ablations where the dataloader always carries negatives. Fixed by gating
    the whole branch on `preference_weight != 0.0`, matching how
    `set_alignment_weight` already gates its own branch.
  - `make_order_negatives` checked `len(negatives) >= max_negatives_per_sample`
    *after* appending a candidate, so `max_negatives_per_sample=0` (or
    negative) still returned one negative before the check ever had a chance
    to stop it. Fixed by checking before appending, and by rejecting negative
    counts in `NegativeSampleConfig.__post_init__` (zero remains valid: "no
    negatives").
  - The fallback `sample_id` (used when a JSONL record has no `id`) was built
    from Python's built-in `hash()`, which is randomized per process by
    default (`PYTHONHASHSEED`), so re-running the same input-less-id dataset
    produced different sample/negative ids on every process, breaking
    reproducibility of anything keyed on them. Fixed with a
    `hashlib.sha256`-based digest of an unambiguous `repr()` encoding.

- **Round 5 (this round, external review of round 4's own code):** An outside
  review of round 4's changes found that round 4 had introduced new,
  independent problems while fixing the round-3 ones:
  - `estimate_order_margin_ceiling` (round 4's name) was documented as a
    "ceiling"/"upper bound" and used to claim margins were "mathematically
    unreachable," but it only averaged the gap over *random Gaussian* token
    sequences. A short gradient-ascent search finds token geometries reaching
    a gap almost 2x higher (~0.16 vs ~0.08 at `tokens=32`) -- so it was a
    typical-case estimate, not a bound, and the "unreachable" language was an
    overclaim not supported by the function's own math. Fixed by renaming to
    `estimate_order_gap_scale`, adding an explicit `mode="random"` (the old
    behavior, now honestly documented) vs. `mode="optimized"` (gradient
    ascent with random restarts, a substantially tighter estimate) split, and
    rewriting every "ceiling"/"unreachable" claim across the codebase and
    docs into "scale estimate, not a certified bound."
  - The round-4 affine-leakage check was documented as rejecting "any
    per-token affine transform," but `_fit_per_feature_affine` only fits a
    *diagonal* (per-feature-independent) map. A fixed channel permutation or
    orthogonal-matrix mixing across features is just as order-preserving and
    was not caught. Fixed by narrowing the documentation to be precise about
    this scope (diagonal-only) and explaining, with a reproduced numerical
    check, why extending the fit to general cross-channel linear mixing would
    be actively counterproductive at RoT's real scale: with tokens fewer than
    the hidden dimension (the normal RoT regime), a full linear fit is
    underdetermined and reconstructs *any* same-shape tensor -- including a
    genuinely independent one -- to near-zero residual, so it would reject
    every content view unconditionally rather than catching a specific bypass.
  - The same check also had a false-positive: a degenerate but genuinely
    order-free view (e.g. one content vector broadcast to every token slot)
    is mechanically a perfect `scale=0, offset=constant` fit and was being
    rejected, even though a representation with no per-token variance cannot
    encode "which position produced this row" in the first place. Fixed by
    requiring the fitted `scale` to be bounded away from zero (relative to
    the view's own magnitude) before treating a fit as a genuine, invertible
    leak.
  All three were verified by direct reproduction before fixing (an
  optimization script confirming the ~0.08 vs ~0.16 gap, a script confirming
  channel-permutation/orthogonal-mixing bypasses the guard, and a script
  confirming the broadcast-vector false positive), and by regression tests
  added alongside the fixes.
- **Round 4:** Generalized the content-view leakage check from "reject a
  constant per-sequence additive offset" to "reject any per-sample,
  per-feature affine map" (`scale * ordered + offset`), since a pure uniform
  rescale (e.g. `predicted_tokens * 2.7`) leaked exactly as much order
  information as mean-centering did but was not being caught. Guarded the new
  check to skip sequences shorter than 4 tokens, because a 2-parameter affine
  fit is trivially exact for 2 data points regardless of whether the tensors
  are actually related -- without the guard, short toy sequences would have
  been false-flagged. Added a Monte Carlo margin-scale helper (later renamed
  and corrected in round 5) after discovering that the default
  `order_margin=0.2` is far out of scale for adjacent-swap negatives at RoT's
  real 32-64 token scale, even though it is easily satisfied at the 4-8 token
  scale this repo's unit tests use. Vectorized `maximum_mean_discrepancy`'s
  kernel computation with batched `torch.cdist` (verified bit-for-bit
  identical outputs and gradients against the original per-sample loop before
  replacing it).
- **Round 3:** `_resolve_content_set_tokens`'s "distinct tensor" check used
  Python `is` identity, which `.clone()`/`.detach()` trivially bypass while
  preserving full order information. The repo's own test demonstrating "how
  to build a content view" used mean-centering, which is an invertible affine
  map and therefore does not strip order information despite looking
  different numerically. Fixed by adding `_reject_ordered_view_leakage`
  (later generalized in round 4) and rewriting the test to use a genuinely
  independent, differently-shaped tensor.
- **Round 2:** The hierarchical hierarchy term silently evaluated to zero
  whenever `negative_ranks` was omitted, degrading to the old flat-triplet
  behavior with no warning. `rollout_holistic_alignment_loss` was defined but
  never called from `forward()` (dead code duplicating inline logic).
  `compute_token_distance_weights`, kept as a "compatibility" alias, silently
  returned wrong-shaped, wrong-semantics output for continuous embeddings
  passed with its old keyword arguments. Fixed by requiring `negative_ranks`
  explicitly (`require_negative_ranks`), wiring `rollout_holistic_alignment_loss`
  into `forward()`, and hard-removing the unsafe alias in favor of
  `binary_token_drift`, which now validates dtype/shape.
- **Round 1:** The original MMD implementation flattened the batch and token
  axes together before computing kernels, so it silently computed one
  batch-pooled two-sample test across unrelated questions instead of a
  per-sample set comparison. The original triplet loss treated all negative
  types (reverse/rotate/adjacent-swap) as an undifferentiated flat set, losing
  VideoComp's actual contribution (the *hierarchical* severity ranking). The
  order-disrupted negative sampler's candidate ordering plus the default
  `max_negatives_per_sample=3` meant `include_rotation=True` was silently dead
  code, and adjacent-swap negatives only ever came from the first two
  positions of the chain regardless of its length. The "Self-Forcing"
  implementation did index-wise, distance-weighted regression of self-forced
  tokens back toward teacher-forced tokens -- structurally the frame-wise
  matching the Self-Forcing paper argues *against*, not the holistic
  distribution-matching rollout the paper actually proposes; it also did not
  detach the teacher-forced target, risking gradient leakage into the
  reference trajectory. Fixed across rounds 1-2 by making MMD per-sample,
  adding severity-ranked hierarchical preference, spreading negative-sampling
  candidates across severities and chain positions, and replacing the
  distance-weighted correction with the (paper-honest) rollout hook described
  above.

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
