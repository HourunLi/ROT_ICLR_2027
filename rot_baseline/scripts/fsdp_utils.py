"""FSDP2 helpers for `scripts/train.py`.

This is additive: `Trainer` only calls into this module when
`--strategy fsdp` is passed explicitly. The existing DeepSpeed and plain-DDP
paths are untouched.

Scope and honesty note (read before trusting this in a real run): this was
written and logic-checked (see `tests/test_fsdp_utils.py` in the parent repo)
using single-process CPU/gloo smoke tests, since this development environment
has no multi-GPU hardware. `fully_shard`, DTensor forward/backward/optimizer
mechanics, and the state-dict gather/scatter round-trip were each verified in
isolation that way -- real multi-rank sharding, NCCL collectives at scale, and
end-to-end training throughput/correctness have NOT been run. Treat the first
real multi-GPU run as the actual test, not a formality, and watch in
particular for: (a) the `_no_split_modules` wrap-class detection actually
matching your checkpoint's real decoder layer class names (see
`resolve_fsdp_wrap_module_types`'s printed summary), (b) OOM at the moment
`fully_shard` first gathers a layer during the first forward pass, and
(c) checkpoint save/load actually round-tripping on your real model before
you rely on it for a long run.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import torch
import torch.nn as nn

try:
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    FSDP2_AVAILABLE = True
except ImportError:
    FSDP2_AVAILABLE = False

try:
    import torch.distributed.checkpoint as dist_checkpoint
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_state_dict,
        set_model_state_dict,
        set_state_dict,
    )

    DCP_AVAILABLE = True
except ImportError:
    DCP_AVAILABLE = False


# Heuristic fallback only used when the underlying HF model does not expose
# `_no_split_modules` (most `transformers` models do). Matched against a
# module's class name with a simple substring check.
_FALLBACK_WRAP_NAME_HINTS = ("decoderlayer", "encoderlayer", "block")


def require_fsdp2() -> None:
    if not FSDP2_AVAILABLE:
        raise RuntimeError(
            "`--strategy fsdp` requires `torch.distributed.fsdp.fully_shard`, "
            "which needs a recent PyTorch (2.4+). Install/upgrade torch, or "
            "use `--strategy deepspeed` / the default DDP path instead."
        )
    if not DCP_AVAILABLE:
        raise RuntimeError(
            "`--strategy fsdp` requires `torch.distributed.checkpoint` "
            "(DCP) for checkpoint save/load. Install/upgrade torch."
        )


def resolve_fsdp_wrap_module_types(backbone: nn.Module, *, is_main_process: bool = True) -> Set[str]:
    """Return the class names that should each become their own FSDP unit.

    Prefers `backbone._no_split_modules` (a standard attribute most
    `transformers.PreTrainedModel` subclasses define, listing every repeated
    block type -- for a VLM like Qwen3-VL this normally covers both the
    vision-tower blocks and the text-decoder blocks). Falls back to a naming
    heuristic only if that attribute is missing or empty, and always prints
    what it decided so a misdetection is visible in the training log rather
    than silently changing memory behavior.
    """

    declared = set(getattr(backbone, "_no_split_modules", None) or [])
    if declared:
        if is_main_process:
            print(f"  [FSDP] wrap classes from `_no_split_modules`: {sorted(declared)}")
        return declared

    discovered = {
        type(module).__name__
        for module in backbone.modules()
        if any(hint in type(module).__name__.lower() for hint in _FALLBACK_WRAP_NAME_HINTS)
    }
    if is_main_process:
        print(
            "  [FSDP] WARNING: backbone has no `_no_split_modules`; falling back to a "
            f"name heuristic. Detected wrap classes: {sorted(discovered)}. Verify this "
            "actually covers your model's real decoder/encoder block classes -- an "
            "incomplete set here silently leaves those layers unsharded, replicated "
            "in full on every rank."
        )
    return discovered


def apply_fsdp(
    model: nn.Module,
    *,
    backbone: nn.Module,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
    is_main_process: bool = True,
) -> nn.Module:
    """Shard `model` with FSDP2, wrapping each transformer block plus the root.

    `backbone` is the specific submodule to search for wrappable transformer
    blocks (e.g. `model.vision_encoder.mllm_model`) -- it does not need to be
    `model` itself, since `CoTCompressorV2` also owns un-sharded-by-default
    modules (`projection_head`, `log_var_vision`/`log_var_lm`) alongside it.
    Wrapping the root `model` last (after every individual block) folds those
    remaining parameters into the root's own FSDP unit, which is required for
    their gradients to be correctly reduce-scattered across ranks -- an
    un-wrapped submodule sitting outside any FSDP unit would silently train a
    different local copy per rank with no gradient sync at all. This mirrors
    the standard "wrap each block, then wrap the root" FSDP2 pattern from
    PyTorch's own reference examples (e.g. torchtitan).
    """

    require_fsdp2()

    wrap_classes = resolve_fsdp_wrap_module_types(backbone, is_main_process=is_main_process)
    mixed_precision = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype)

    wrapped = 0
    for module in backbone.modules():
        if type(module).__name__ in wrap_classes:
            fully_shard(module, mp_policy=mixed_precision)
            wrapped += 1

    fully_shard(model, mp_policy=mixed_precision)

    if is_main_process:
        print(f"  [FSDP] wrapped {wrapped} transformer block(s) individually, plus the model root.")
        if wrapped == 0:
            print(
                "  [FSDP] WARNING: 0 blocks matched the wrap classes above. The whole "
                "model became a single FSDP unit (still sharded, but forward/backward "
                "communication will not overlap across layers, and this often signals "
                "the wrap-class detection missed your model's real layer names)."
            )

    return model


def gather_submodule_state_dict(
    root_model: nn.Module,
    submodule: nn.Module,
    prefix: str,
) -> "Dict[str, torch.Tensor]":
    """Full (unsharded), CPU state dict for one submodule, gathered to rank 0.

    Returns keys relative to `submodule` itself (e.g. `"0.weight"`), matching
    what a plain, non-distributed `submodule.state_dict()` would have
    produced -- so callers can keep writing/reading the exact checkpoint
    format the non-FSDP code paths already use.

    Deliberately does not use `get_model_state_dict(..., submodules={...})`:
    that parameter is deprecated (removal flagged for torch 2.5) in favor of
    gathering the full model state dict and filtering client-side, which is
    what this does.

    Every rank must call this (it performs a collective all-gather
    internally); only rank 0's return value has the real data when
    `cpu_offload=True` is used implicitly by the full-state-dict path -- the
    caller should guard the actual file write with `is_main_process`, not
    the call to this function itself.
    """

    require_fsdp2()
    full_state_dict = get_model_state_dict(
        root_model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )
    return {key[len(prefix) :]: value for key, value in full_state_dict.items() if key.startswith(prefix)}


def scatter_submodule_state_dict(
    root_model: nn.Module,
    submodule_state_dict: "Dict[str, torch.Tensor]",
    prefix: str,
    *,
    strict: bool = False,
) -> Any:
    """Inverse of `gather_submodule_state_dict`: broadcast rank 0's CPU dict
    into every rank's local shards.

    Every rank must call this (it is a collective broadcast); only rank 0
    needs `submodule_state_dict` to contain real tensors, but all ranks must
    pass a dict with the same keys (other ranks may pass the same dict
    loaded independently from disk, or an identical structure with
    meta/empty tensors -- in this codebase every rank reads the same
    checkpoint file from a shared filesystem, so this is not a concern).
    """

    require_fsdp2()
    prefixed = {f"{prefix}{key}": value for key, value in submodule_state_dict.items()}
    return set_model_state_dict(
        root_model,
        model_state_dict=prefixed,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=strict),
    )


def gather_full_state_dict(model: nn.Module) -> "Dict[str, torch.Tensor]":
    """Full (unsharded), CPU state dict for the whole model, gathered to rank 0.

    Use only for genuinely small trainable subsets (LoRA adapters,
    projection heads) or models that comfortably fit in one rank's CPU
    memory -- for `full_finetuning=True` (a full backbone under FSDP), use
    `save_sharded_checkpoint`/`load_sharded_checkpoint` instead, which never
    materializes the full model on any single rank.
    """

    require_fsdp2()
    return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))


def save_sharded_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    checkpoint_dir: "str | Path",
) -> None:
    """DCP sharded save: each rank writes only its own shard, so this never
    gathers the full model onto one rank. Required for `full_finetuning=True`
    (a full backbone under FSDP), where a full-state-dict gather could OOM
    rank 0. Every rank must call this.

    Produces a *directory* of shards, not a single HF-format file -- it is
    not a drop-in replacement for `torch.save(state_dict, path)` and is not
    directly loadable by `scripts/evaluate.py`/`scripts/convert_to_safetensors.py`.
    Consolidating a sharded checkpoint into a single HF-format file is not
    implemented here; see the parent repo's HANDOFF.md for this gap.
    """

    require_fsdp2()
    checkpoint_dir = Path(checkpoint_dir)
    if optimizer is not None:
        model_state_dict, optimizer_state_dict = get_state_dict(model, optimizer)
        state_dict = {"model": model_state_dict, "optimizer": optimizer_state_dict}
    else:
        state_dict = {"model": get_model_state_dict(model)}
    dist_checkpoint.save(state_dict, checkpoint_id=str(checkpoint_dir))


def load_sharded_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    checkpoint_dir: "str | Path",
) -> None:
    """Inverse of `save_sharded_checkpoint`. Every rank must call this."""

    require_fsdp2()
    checkpoint_dir = Path(checkpoint_dir)
    if optimizer is not None:
        model_state_dict, optimizer_state_dict = get_state_dict(model, optimizer)
        state_dict = {"model": model_state_dict, "optimizer": optimizer_state_dict}
        dist_checkpoint.load(state_dict, checkpoint_id=str(checkpoint_dir))
        set_state_dict(
            model,
            optimizer,
            model_state_dict=state_dict["model"],
            optim_state_dict=state_dict["optimizer"],
        )
    else:
        state_dict = {"model": get_model_state_dict(model)}
        dist_checkpoint.load(state_dict, checkpoint_id=str(checkpoint_dir))
        set_model_state_dict(model, model_state_dict=state_dict["model"])


def gather_embedding_rows(embedding: nn.Module, row_indices: Iterable[int]) -> Dict[int, torch.Tensor]:
    """Read specific rows out of `embedding.weight`, DTensor-aware.

    Unlike `gather_submodule_state_dict` (which offloads to rank 0 only), this
    uses `DTensor.full_tensor()`, a collective that replicates the *whole*
    weight matrix onto every rank -- acceptable here because we only read a
    couple of rows (special-token embeddings), never the full backbone. Every
    rank must call this. Returns plain CPU tensors, identical on every rank.
    """

    weight = embedding.weight.data
    full_weight = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
    return {idx: full_weight[idx].detach().cpu().clone() for idx in row_indices}


def scatter_embedding_rows(embedding: nn.Module, row_updates: Dict[int, torch.Tensor]) -> None:
    """Inverse of `gather_embedding_rows`: overwrite specific rows of
    `embedding.weight` in place, DTensor-aware.

    Every rank must call this with the same `row_updates` (every rank in this
    codebase reads the same checkpoint file from a shared filesystem, so
    that's not a concern in practice). A plain in-place `weight[idx].copy_()`
    does not work correctly when `weight` is a sharded DTensor -- this instead
    gathers the full tensor, mutates the plain copy, and redistributes it back
    into the original DTensor's sharding via `distribute_tensor`.
    """

    weight = embedding.weight.data
    if hasattr(weight, "full_tensor"):
        from torch.distributed.tensor import distribute_tensor

        full_weight = weight.full_tensor()
        for idx, value in row_updates.items():
            full_weight[idx] = value.to(device=full_weight.device, dtype=full_weight.dtype)
        new_dtensor = distribute_tensor(full_weight, weight.device_mesh, weight.placements)
        weight.copy_(new_dtensor)
    else:
        for idx, value in row_updates.items():
            weight[idx].copy_(value.to(device=weight.device, dtype=weight.dtype))
