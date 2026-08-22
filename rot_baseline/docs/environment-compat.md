# Environment Compatibility Notes

> Recorded: 2026-08-19  
> Context: Stage 1 baseline training with Qwen3-VL-4B-Instruct on GSM8k-Aug-NL  
> Official reference: [TencentBAC/RoT](https://github.com/TencentBAC/RoT)

## Summary

The official RoT baseline renders CoT text as **single-line images** (fixed height 32px, dynamic width) and passes them directly to the Qwen3-VL processor. **No aspect-ratio handling exists in the official repo.**

On our environment (`transformers 5.15.0`, `qwen-vl-utils 0.0.14`), training crashes at step ~2 with:

```
ValueError: absolute aspect ratio must be smaller than 200, got 213.0
```

We applied compatibility patches (see below). They are **required to run training**, not optional optimizations.

---

## Root Cause

Qwen3-VL's `smart_resize` (in both `qwen_vl_utils` and `transformers`) enforces a hard limit: **aspect ratio must be < 200**.

The subtle failure mode:

1. `text_to_image.py` renders long CoT as a single line, e.g. `6816 × 32` (ratio 213:1).
2. `smart_resize` rounds each dimension to multiples of 28: `32 → 28`, `6816 → 6804`.
3. After rounding, ratio becomes `6804/28 ≈ 243`, which exceeds 200.
4. Even images at ratio 199:1 can fail after rounding (e.g. `6368×32 → 6356×28`, ratio 227).

### Dataset impact (GSM8k-Aug train, first 10k samples)

| Metric | Count | Percentage |
|--------|-------|------------|
| Single-line ratio > 200 (immediate crash) | 3 | 0.03% |
| Ratio > 200 after smart_resize rounding | 11 | 0.11% |
| Affected by clamp170 safety net | 15 | 0.15% |
| Max observed ratio | 249:1 | — |

>99.85% of samples behave identically to the official baseline.

---

## Official Repo Comparison

| Component | [TencentBAC/RoT](https://github.com/TencentBAC/RoT) | Our patches |
|-----------|-----------------------------------------------------|-------------|
| `text_to_image.py` | Single-line, no width limit | Wrap at max ratio + multi-line fallback |
| `ocr_wrapper.py` | Direct processor call, no clamp | `_clamp_aspect_ratio(max_ratio=170)` |
| `ocr_wrapper.py` | `last_hidden_state` for Qwen3-VL | Prefer `pooler_output` (transformers 5.x) |
| `ocr_wrapper.py` | `mllm_model.language_model` | Nested path fallback for transformers 5.x |
| `requirements.txt` | `transformers>=4.46.0` (unpinned) | Actually installed: 5.15.0 |

Official repo has **no documentation or code** addressing this issue.

---

## Our Fixes (keep these)

### 1. `models/text_to_image.py`

- Added `max_aspect_ratio=199.0` and automatic line wrapping for very long CoT.
- Preserves full text content (multi-line instead of ultra-wide single line).
- Affects only samples whose rendered width would exceed ~6368px.

### 2. `models/ocr_wrapper.py` — `_clamp_aspect_ratio(max_ratio=170)`

- Safety net for the smart_resize rounding edge case (ratios 170–199).
- Ensures height ≥ 28px (one patch).
- Horizontally scales ~0.15% of samples; may slightly affect OCR embeddings for those samples.

**Why 170 and not 199:** After rounding to multiples of 28, a 199:1 input can still exceed 200:1. 170 provides safe margin (worst case after rounding ≈ 194:1).

### 3. `models/ocr_wrapper.py` — transformers 5.x compatibility

- `pooler_output` instead of `last_hidden_state` for Qwen3-VL vision embeddings (2560-dim vs 1024-dim).
- `get_language_model()` checks both `.language_model` and `.model.language_model`.

These are independent of aspect ratio but also required on transformers 5.x.

---

## Recommendation

- **Keep all patches** for current environment.
- Do **not** revert to official single-line-only rendering without pinning older transformers/qwen-vl-utils versions.
- If strict baseline reproduction is needed later, consider pinning:
  - `transformers==4.46.x` (or whichever version the authors used)
  - Matching `qwen-vl-utils` version
  - And re-validating whether the 200:1 limit exists in that version.

---

## Training Log Reference

- Successful restart after fix: `output/logs/stage1/train_20260819_145302.log`
- Failed attempts (aspect ratio crash): `train_20260819_143845.log`, `144123`, `144341`, `144628`, `144905`
