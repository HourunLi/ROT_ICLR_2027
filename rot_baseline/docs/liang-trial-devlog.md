# liang_trial Branch Development Log

> Updated: 2026-08-23  
> Base: `main` @ `391ce70` (official RoT baseline vendored + `rot_extensions`)  
> Branch: `liang_trial` only — **never push to `main`**

This document summarizes code changes, interim training results, and logic-level bugs we hit while integrating our ROT alignment extensions into the official two-stage RoT pipeline.

---

## 1. What We Added vs `main`

### 1.1 Core innovation wiring (`rot_extensions` → `train.py`)

| Component | Purpose |
|-----------|---------|
| `CoTDataset` negative grouping | Load `gsm8kaug_train_with_negatives.jsonl`; group anchor + order-negatives per sample |
| `collate_fn` | Pass `negative_cots` / `negative_ranks` into the batch |
| `Trainer` ROT hook | Instantiate `ROTAlignmentLoss` when `rot_alignment.enabled: true` |
| `train_epoch` | Add `rot_out.total` to baseline loss; log `ROT/*` metrics to TensorBoard |
| Conditional `negative_cot_texts` | Only passed to `model.forward()` when alignment is enabled (Stage 1 stays clean) |

### 1.2 Model changes

| File | Change |
|------|--------|
| `models/cot_compressor.py` | `forward(negative_cot_texts=...)`; export `predicted_tokens` / `positive_tokens` / `negative_tokens` for preference loss |
| `models/ocr_wrapper.py` | transformers 5.x + Peft wrappers: resolve `visual` tower safely; `pooler_output` for Qwen3-VL embeddings |
| `models/text_to_image.py` | Long CoT aspect-ratio clamp / wrap (see `environment-compat.md`) |

### 1.3 Configs & launch scripts

| File | Role |
|------|------|
| `configs/stage2_baseline_config.yaml` | Pure RoT Stage II (`rot_alignment.enabled: false`) |
| `configs/stage2_optimized_config.yaml` | Stage II + preference loss (`preference_weight: 1.0`, point=0) |
| `configs/stage3_config_qwen3vl_4b.yaml` | Planned rollout-alignment stage (not run yet) |
| `run_stage2_baseline.sh` / `run_stage2_optimized.sh` | Parallel Stage II on GPU 1–3 / 4–6 via `deepspeed --include` |
| `run_after_stage1.sh` | Watcher: wait for final Stage I ckpt, then launch both Stage II jobs |
| `run_pipeline_baseline.sh` | Sequential Stage I → II baseline |

Stage I is **shared** between baseline and optimized (projection head only, no `ROTAlignmentLoss`).

---

## 2. Interim Training Results (as of 2026-08-23)

Metrics from `output/logs/*/training_log.jsonl` and live tmux progress.

### Stage I (complete)

| Metric | Start (step 5) | End (step 4005) |
|--------|----------------|-----------------|
| total loss | 157.9 | **1.20** |
| lm_loss | 156.7 | **0.22** |
| vision_loss | 0.114 | **0.098** |

- Checkpoint: `output/checkpoints/stage1/best_model` (used by Stage II configs)
- Convergence looks healthy; projection head learned alignment + `<img_end>`/answer CE.

### Stage II Baseline (in progress, ~12% epoch 1)

| Metric | Start | Current (~step 1880) |
|--------|-------|----------------------|
| lm_loss | 32.3 | **0.13** |
| vision_loss | 0.110 | **0.093** |

Pure RoT LoRA fine-tuning; no ROT alignment term.

### Stage II Optimized (in progress, ~11% epoch 1)

| Metric | Start | Current (~step 3385) |
|--------|-------|----------------------|
| lm_loss | 33.2 | **0.13** |
| vision_loss | 0.108 | **1.15** (elevated — preference branch active) |
| ROTAlignmentLoss | — | Running after fixes below; no skip warnings in latest run |

**Not yet available:** Pass@1 on GSM8k-Aug / OOD sets — need eval after checkpointing.

---

## 3. Logic Bugs Found & Fixes

### 3.1 `Trainer.tokenizer` used before assignment

- **Symptom:** `AttributeError: 'Trainer' object has no attribute 'tokenizer'` when `rot_alignment.enabled: true`
- **Cause:** ROT dataset override ran before `self.tokenizer = self.model.tokenizer`
- **Fix:** Move ROT initialization block to after tokenizer + default `CoTDataset` load; remove duplicate block

### 3.2 Negative sample grouping by raw `id`

- **Symptom:** Optimized loader reported anchors but preference loss had empty / wrong negatives
- **Cause:** Negatives use ids like `0::neg::swap_0_1`, not equal to anchor id `0`
- **Fix:** Strip `::neg::` suffix when grouping in `CoTDataset`

### 3.3 Peft-wrapped model: vision encoder not found

- **Symptom:** `UnboundLocalError: vision_tower referenced before assignment` in Stage II
- **Cause:** After LoRA, `mllm_model.visual` lives under `base_model`; naive attribute walk failed
- **Fix:** `_resolve_vision_tower()` in `ocr_wrapper.py` — traverse `get_base_model` / `base_model` / `model` without calling `nn.Module.__call__`

### 3.4 `negative_cot_texts` not in `CoTCompressor.forward`

- **Symptom:** `TypeError: unexpected keyword argument 'negative_cot_texts'`
- **Fix:** Extend `forward` signature; encode negatives; return token tensors for loss

### 3.5 Token length mismatch for `ROTAlignmentLoss`

- **Symptom:** `` `anchor_tokens` must match the negative token sequence shape ``
- **Cause:** Positive / predicted / negative CoTs render to different token counts
- **Fix:** Pad all three to `shared_max_t` before stacking

### 3.6 Tensor slice bug in padding helper

- **Symptom:** `expanded size 2560 must match existing size 82`
- **Cause:** Used `e.squeeze(0)[:, :t]` (wrong dim) instead of `e.squeeze(0)[:t, :]`
- **Fix:** Correct slice axis in `_pad_and_stack`

### 3.7 `negative_ranks` not passed correctly

- **Symptom:** `` `negative_ranks` are required when hierarchical preference is enabled ``
- **Cause:** Fragile metadata wrapper around `negative_rank_tensor()` failed silently
- **Fix:** Build `[B, N]` rank matrix directly in `train_epoch` from collated `negative_ranks`

### 3.8 `run_after_stage1.sh` false start

- **Symptom:** Reported "All Stage II runs complete" while Stage I still training
- **Cause:** Watcher matched any `checkpoint_step_*` > 1GB, not final epoch ckpt; `wait` ignored exit codes
- **Fix:** Wait for `best_model` or `checkpoint_epoch_*`; check exit codes; use `deepspeed --include` for GPU binding

### 3.9 DeepSpeed GPU mapping

- **Symptom:** Stage II OOM on GPU 0 (shared with another user's process)
- **Cause:** `CUDA_VISIBLE_DEVICES` ignored when `--num_gpus` used without `--include`
- **Fix:** Dedicated launch scripts with `deepspeed --include localhost:1,2,3` etc.

### 3.10 Checkpoint cleanup timing

- **Symptom:** Disk filled to 100%; NCCL timeout during save
- **Fix:** Pre-save cleanup in `save_checkpoint()`; `keep_last_n_checkpoints: 1` for Stage II configs

---

## 4. Environment Compatibility (unchanged from main patches)

See [`environment-compat.md`](./environment-compat.md) for:

- Qwen3-VL aspect ratio > 200 crash on long single-line CoT renders
- transformers 5.x `pooler_output` vs `last_hidden_state` (2560 vs 1024 dim)
- Nested `language_model` path under Peft / Qwen3-VL

These are **required** on our stack, not optional optimizations.

---

## 5. Known Open Issues

1. **Optimized `vision_loss` elevated (~1.15)** while `lm_loss` is low — expected when preference term is on; monitor whether it helps or hurts eval accuracy.
2. **No eval numbers yet** — training still in epoch 1; need `scripts/evaluate.py` on saved checkpoints.
3. **Stage III** config exists but not validated end-to-end.
4. **Large JSONL / checkpoints / logs** are local-only (see `.gitignore`); not committed to git.

---

## 6. How to Reproduce

```bash
conda activate liang_trial
cd rot_baseline

# Stage I (once)
bash run_train_stage1.sh   # or 6-GPU variant

# Stage II parallel
bash run_stage2_baseline.sh    # GPU 1,2,3
bash run_stage2_optimized.sh   # GPU 4,5,6
```

Data & models: place under `data/GSM8k-Aug-NL/` and `ckpt/` locally (not in repo).

---

## 7. File Checklist (code-only commits)

Committed on `liang_trial`:

- `rot_baseline/scripts/train.py`
- `rot_baseline/models/{cot_compressor,ocr_wrapper,text_to_image}.py`
- `rot_baseline/configs/stage{1,2,3}*_*.yaml`
- `rot_baseline/run_*.sh` launch scripts
- `rot_baseline/docs/*.md`

Excluded: `output/`, large `data/*.jsonl`, `ckpt/`, `.cursor/`
