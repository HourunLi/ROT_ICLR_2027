"""Logic tests for `rot_baseline/scripts/fsdp_utils.py`.

No multi-GPU hardware is available in this development environment, so these
run FSDP2 in the degenerate world_size=1 case over the `gloo` backend (CPU).
That validates the wrap-policy detection, the `fully_shard` call sequence,
and the state-dict gather/scatter round-trip mechanics in isolation -- it
does NOT validate real multi-rank sharding, NCCL collectives, or anything
about actual multi-GPU memory/throughput behavior. Treat a real multi-GPU
run as the first real test of that part; see the module docstring in
fsdp_utils.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

ROT_BASELINE_ROOT = Path(__file__).resolve().parents[1] / "rot_baseline"
if str(ROT_BASELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ROT_BASELINE_ROOT))

fsdp_utils = pytest.importorskip("scripts.fsdp_utils")

if not fsdp_utils.FSDP2_AVAILABLE:
    pytest.skip("torch.distributed.fsdp.fully_shard is not available (needs torch>=2.4)", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def _single_process_group():
    """Spin up a world_size=1 gloo process group for the module's tests.

    FSDP2 and the DCP state-dict helpers require an initialized process
    group even in the single-rank case.
    """

    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29601")
    dist.init_process_group(backend="gloo", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


class _DecoderLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.linear(x)


class _Backbone(nn.Module):
    """Stands in for `vision_encoder.mllm_model`: exposes `_no_split_modules`
    the way a real `transformers.PreTrainedModel` subclass would."""

    _no_split_modules = ["_DecoderLayer"]

    def __init__(self, dim: int = 8, num_layers: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_DecoderLayer(dim) for _ in range(num_layers)])

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        for layer in self.layers:
            x = layer(x)
        return x


class _CoTCompressorLike(nn.Module):
    """Stands in for `CoTCompressorV2`: a backbone plus a small, separately
    -owned trainable head sitting outside the backbone."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.vision_encoder = nn.Module()
        self.vision_encoder.mllm_model = _Backbone(dim=dim)
        self.projection_head = nn.Sequential(nn.Linear(dim, dim), nn.Linear(dim, dim))

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.projection_head(self.vision_encoder.mllm_model(x))


def test_resolve_wrap_module_types_prefers_no_split_modules():
    backbone = _Backbone()
    assert fsdp_utils.resolve_fsdp_wrap_module_types(backbone) == {"_DecoderLayer"}


def test_resolve_wrap_module_types_falls_back_to_heuristic():
    class UnlabeledBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)

    class NoAttrBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([UnlabeledBlock() for _ in range(2)])

    detected = fsdp_utils.resolve_fsdp_wrap_module_types(NoAttrBackbone())
    assert detected == {"UnlabeledBlock"}


def test_apply_fsdp_wraps_layers_and_root_and_stays_trainable():
    torch.manual_seed(0)
    model = _CoTCompressorLike()

    fsdp_utils.apply_fsdp(model, backbone=model.vision_encoder.mllm_model)

    # Every decoder layer's parameters, and the root-owned projection_head's
    # parameters, must have become DTensor-backed -- if projection_head were
    # left outside every FSDP unit, its gradients would silently never sync
    # across ranks in a real multi-GPU run.
    for name, param in model.named_parameters():
        assert type(param.data).__name__ == "DTensor", f"{name} was not sharded"

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 8)
    loss = model(x).sum()
    loss.backward()
    optimizer.step()  # must not raise


def test_apply_fsdp_zero_matched_layers_still_wraps_root(capsys):
    """If wrap-class detection matches nothing, the model must still end up
    as one FSDP unit (correct but slow), not silently unwrapped."""

    model = _CoTCompressorLike()
    empty_backbone = nn.Module()
    empty_backbone.add_module("noop", nn.Linear(8, 8))

    fsdp_utils.apply_fsdp(model, backbone=empty_backbone)

    assert type(model.projection_head[0].weight.data).__name__ == "DTensor"
    assert "WARNING" in capsys.readouterr().out


def test_submodule_state_dict_round_trip_matches_plain_format():
    torch.manual_seed(0)
    source = _CoTCompressorLike()
    fsdp_utils.apply_fsdp(source, backbone=source.vision_encoder.mllm_model)

    gathered = fsdp_utils.gather_submodule_state_dict(source, source.projection_head, "projection_head.")

    # Keys must match a plain (non-distributed) state_dict() exactly, since
    # this is meant to be a drop-in replacement for that call in the
    # existing (non-FSDP) checkpoint code.
    plain_reference = _CoTCompressorLike().projection_head.state_dict()
    assert set(gathered.keys()) == set(plain_reference.keys())

    target = _CoTCompressorLike()
    fsdp_utils.apply_fsdp(target, backbone=target.vision_encoder.mllm_model)
    result = fsdp_utils.scatter_submodule_state_dict(target, gathered, "projection_head.")

    assert result.missing_keys == []
    assert result.unexpected_keys == []

    reloaded = fsdp_utils.gather_submodule_state_dict(target, target.projection_head, "projection_head.")
    for key in gathered:
        assert torch.allclose(gathered[key], reloaded[key]), f"{key} did not round-trip"


def test_gather_full_state_dict_covers_every_parameter():
    torch.manual_seed(0)
    model = _CoTCompressorLike()
    fsdp_utils.apply_fsdp(model, backbone=model.vision_encoder.mllm_model)

    full = fsdp_utils.gather_full_state_dict(model)

    expected_keys = {f"vision_encoder.mllm_model.{k}" for k in model.vision_encoder.mllm_model.state_dict()}
    expected_keys |= {f"projection_head.{k}" for k in model.projection_head.state_dict()}
    assert set(full.keys()) == expected_keys


def test_sharded_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    source = _CoTCompressorLike()
    fsdp_utils.apply_fsdp(source, backbone=source.vision_encoder.mllm_model)
    optimizer = torch.optim.AdamW(source.parameters(), lr=1e-3)
    loss = source(torch.randn(2, 8)).sum()
    loss.backward()
    optimizer.step()

    checkpoint_dir = tmp_path / "sharded_ckpt"
    fsdp_utils.save_sharded_checkpoint(source, optimizer, checkpoint_dir)
    assert checkpoint_dir.exists()

    target = _CoTCompressorLike()
    fsdp_utils.apply_fsdp(target, backbone=target.vision_encoder.mllm_model)
    target_optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
    fsdp_utils.load_sharded_checkpoint(target, target_optimizer, checkpoint_dir)

    source_full = fsdp_utils.gather_full_state_dict(source)
    target_full = fsdp_utils.gather_full_state_dict(target)
    for key in source_full:
        assert torch.allclose(source_full[key], target_full[key]), f"{key} did not round-trip"


def test_embedding_rows_round_trip_under_fsdp():
    torch.manual_seed(0)

    class _EmbeddingOwner(nn.Module):
        def __init__(self, vocab: int = 16, dim: int = 8) -> None:
            super().__init__()
            self.vision_encoder = nn.Module()
            self.vision_encoder.mllm_model = _Backbone(dim=dim)
            self.embed_tokens = nn.Embedding(vocab, dim)
            self.projection_head = nn.Linear(dim, dim)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.projection_head(self.vision_encoder.mllm_model(x))

    model = _EmbeddingOwner()
    reference_rows = {
        3: model.embed_tokens.weight.data[3].clone(),
        7: model.embed_tokens.weight.data[7].clone(),
    }

    fsdp_utils.apply_fsdp(model, backbone=model.vision_encoder.mllm_model)
    assert type(model.embed_tokens.weight.data).__name__ == "DTensor"

    untouched_idx = 0
    untouched_before = fsdp_utils.gather_embedding_rows(model.embed_tokens, [untouched_idx])[untouched_idx]

    gathered = fsdp_utils.gather_embedding_rows(model.embed_tokens, reference_rows.keys())
    for idx, expected in reference_rows.items():
        assert torch.allclose(gathered[idx], expected)

    new_values = {idx: torch.randn_like(expected) for idx, expected in reference_rows.items()}
    fsdp_utils.scatter_embedding_rows(model.embed_tokens, new_values)

    reloaded = fsdp_utils.gather_embedding_rows(model.embed_tokens, new_values.keys())
    for idx, expected in new_values.items():
        assert torch.allclose(reloaded[idx], expected), f"row {idx} did not round-trip"

    # A row that was never scattered into must be unaffected.
    untouched_after = fsdp_utils.gather_embedding_rows(model.embed_tokens, [untouched_idx])[untouched_idx]
    assert torch.allclose(untouched_before, untouched_after)


def test_require_fsdp2_raises_clear_error_when_unavailable(monkeypatch):
    monkeypatch.setattr(fsdp_utils, "FSDP2_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="strategy fsdp"):
        fsdp_utils.require_fsdp2()
