# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2 sharded loading of general transformers 5 WeightConverters (CPU, no process group)."""

import os
import sys
import tempfile

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from transformers5_loading import require_core_model_loading  # noqa: E402

require_core_model_loading()


def _tp():
    _load_native()
    import importlib
    return importlib.import_module("unsloth.models.tp_native")


class _TinyVisionAttn(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias = True)
        self.k_proj = nn.Linear(hidden, hidden, bias = True)
        self.v_proj = nn.Linear(hidden, hidden, bias = True)


class _TinyVisionModel(nn.Module):
    base_model_prefix = ""

    def __init__(self, hidden = 8):
        super().__init__()
        self.config = type("Cfg", (), {"model_type": "tiny_vision_test"})()
        self.attn = _TinyVisionAttn(hidden)


def test_chunk_qkv_weight_and_bias_sharded_and_read_once(monkeypatch):
    """Chunk(dim=0) converts fused attn.qkv.{weight,bias} into q/k/v_proj once and slices dim-0 per rank."""
    import transformers.conversion_mapping as conversion_mapping
    from accelerate import init_empty_weights
    from safetensors.torch import save_file
    from transformers.core_model_loading import Chunk, WeightConverter

    tp = _tp()
    hidden = 8
    torch.manual_seed(0)
    fused_weight = torch.randn(3 * hidden, hidden, dtype = torch.float32)
    fused_bias = torch.randn(3 * hidden, dtype = torch.float32)
    want_w = dict(zip(("q_proj", "k_proj", "v_proj"), torch.chunk(fused_weight, 3, dim = 0)))
    want_b = dict(zip(("q_proj", "k_proj", "v_proj"), torch.chunk(fused_bias, 3, dim = 0)))

    converter = WeightConverter(
        source_patterns = ["attn.qkv"],
        target_patterns = ["attn.q_proj", "attn.k_proj", "attn.v_proj"],
        operations = [Chunk(dim = 0)],
    )
    monkeypatch.setattr(
        conversion_mapping,
        "get_model_conversion_mapping",
        lambda model, key_mapping = None: [converter],
    )

    with tempfile.TemporaryDirectory() as d:
        ckpt_path = os.path.join(d, "model.safetensors")
        save_file(
            {"attn.qkv.weight": fused_weight, "attn.qkv.bias": fused_bias},
            ckpt_path,
            metadata = {"format": "pt"},
        )
        index = {"attn.qkv.weight": ckpt_path, "attn.qkv.bias": ckpt_path}

        # Without stacked_experts (TP), the refusal is preserved.
        with init_empty_weights():
            meta_tp = _TinyVisionModel(hidden)
        assert tp._checkpoint_aliases(meta_tp, index)["attn.q_proj.weight"] is None

        # With stacked_experts=True (FSDP2), all three targets map to the same _ConversionGroup.
        with init_empty_weights():
            meta_fsdp = _TinyVisionModel(hidden)
        aliases = tp._checkpoint_aliases(meta_fsdp, index, stacked_experts = True)
        w_keys = [aliases[f"attn.{p}.weight"] for p in ("q_proj", "k_proj", "v_proj")]
        assert all(isinstance(k, tp._ConversionKey) for k in w_keys)
        assert w_keys[0].group is w_keys[1].group is w_keys[2].group

        # Track actual safetensors reads of fused checkpoint tensors.
        read_counts = {}
        orig_full = tp._SliceReader.full

        def spy_full(self, key):
            if isinstance(key, str):
                read_counts[key] = read_counts.get(key, 0) + 1
            return orig_full(self, key)

        monkeypatch.setattr(tp._SliceReader, "full", spy_full)

        # Simulate 2-rank FSDP2 dim-0 sharding of Linear weights, full biases.
        world = 2
        for rank in range(world):
            read_counts.clear()
            with init_empty_weights():
                model = _TinyVisionModel(hidden)
            linear_weights = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
            start = rank * (hidden // world)
            stop = (rank + 1) * (hidden // world)

            def read_local(old, reader, key):
                if id(old) not in linear_weights:
                    return None
                local = reader.rows_to(key, start, stop, old.dtype, torch.device("cpu"))
                return nn.Parameter(local, requires_grad = old.requires_grad)

            reader, sharded_numel, full_numel = tp._fill_from_checkpoint(
                model,
                d,
                {},
                torch.device("cpu"),
                read_local,
                stacked_experts = True,
            )

            # Fused weight was sliced directly via _chunk_dim0_slice (0 whole-tensor reads);
            # fused bias was read once via _ConversionCache.
            assert read_counts == {"attn.qkv.bias": 1}
            assert reader._conversion_cache._pending == {}
            assert sharded_numel == 3 * hidden * hidden
            assert full_numel == 3 * hidden

            for proj in ("q_proj", "k_proj", "v_proj"):
                mod = getattr(model.attn, proj)
                assert torch.equal(mod.weight.detach(), want_w[proj][start:stop])
                assert torch.equal(mod.bias.detach(), want_b[proj])
                # Sliced weight owns compact storage (not a view into the 3*hidden fused tensor).
                assert mod.weight.untyped_storage().nbytes() == mod.weight.numel() * 4


def test_conversion_cache_validates_tensor_type_and_shape():
    import pytest

    tp = _tp()

    class _FakeConverter:
        def __init__(self, result):
            self._result = result
            self.collected_tensors = {}
            self.layer_targets = {}

        def add_tensor(self, *args, **kwargs):
            pass

        def convert(self, *args, **kwargs):
            return self._result

    class _FakeReader:
        def full(self, key):
            return torch.zeros(2, 2)

    model = _TinyVisionModel(hidden = 4)
    cache = tp._ConversionCache(_FakeReader(), model)

    # Non-Tensor output raises _TensorByTensorUnsupported.
    bad_type_group = tp._ConversionGroup(
        _FakeConverter({"attn.q_proj.weight": "not_a_tensor"}),
        "attn.q_proj.weight",
        (("attn.qkv", "attn.qkv.weight"),),
    )
    with pytest.raises(tp._TensorByTensorUnsupported, match = "instead of Tensor"):
        cache.pop(tp._ConversionKey(bad_type_group, "attn.q_proj.weight"))

    # Wrong shape raises ValueError.
    bad_shape_group = tp._ConversionGroup(
        _FakeConverter({"attn.q_proj.weight": torch.zeros(2, 4)}),
        "attn.q_proj.weight",
        (("attn.qkv", "attn.qkv.weight"),),
    )
    with pytest.raises(ValueError, match = "has shape"):
        cache.pop(tp._ConversionKey(bad_shape_group, "attn.q_proj.weight"))


def test_match_converter_preserves_shared_source_pattern_across_scopes():
    from types import SimpleNamespace

    tp = _tp()

    vision_conv = SimpleNamespace(
        scope_prefix = "vision_model",
        target_patterns = ["attention.q_proj", "attention.k_proj", "attention.v_proj"],
    )
    audio_conv = SimpleNamespace(
        scope_prefix = "audio_tower",
        target_patterns = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
    )
    candidates = [vision_conv, audio_conv]
    # Only the vision converter survived filtering; audio needs an additional transpose.
    assert tp._match_converter([vision_conv], "audio_tower.attention.q_proj.weight", None) is None
    assert tp._match_converter([vision_conv], "vision_model.self_attn.q_proj.weight", None) is None

    assert (
        tp._match_converter(candidates, "vision_model.layer.0.attention.q_proj.weight", None)
        is vision_conv
    )
    assert (
        tp._match_converter(candidates, "audio_tower.layer.0.self_attn.q_proj.weight", None)
        is audio_conv
    )
    assert (
        tp._match_converter(
            candidates, "model.audio_tower.layer.0.self_attn.q_proj.weight", "model"
        )
        is audio_conv
    )
    assert (
        tp._match_converter(candidates, "other_scope.layer.0.attention.q_proj.weight", None) is None
    )


def test_keys_to_ignore_on_load_missing_initialized_via_init_weights():
    from accelerate import init_empty_weights
    from safetensors.torch import save_file

    tp = _tp()

    class _LayerScale(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.lambda1 = nn.Parameter(torch.ones(hidden))

    class _ModelWithIgnoredMissing(nn.Module):
        _keys_to_ignore_on_load_missing = [r"layer_scale\.lambda1"]

        def __init__(self, hidden):
            super().__init__()
            self.proj = nn.Linear(hidden, hidden, bias = False)
            self.layer_scale = _LayerScale(hidden)

        def _init_weights(self, module):
            if isinstance(module, _LayerScale):
                nn.init.constant_(module.lambda1, 0.25)

    hidden = 4
    w = torch.arange(hidden * hidden, dtype = torch.float32).reshape(hidden, hidden)
    with tempfile.TemporaryDirectory() as d:
        save_file({"proj.weight": w}, os.path.join(d, "model.safetensors"))
        with init_empty_weights():
            model = _ModelWithIgnoredMissing(hidden)

        tp._fill_from_checkpoint(
            model,
            d,
            {},
            torch.device("cpu"),
            lambda old, reader, key: None,
            stacked_experts = True,
        )

        assert torch.equal(model.proj.weight.detach(), w)
        assert torch.equal(model.layer_scale.lambda1.detach(), torch.full((hidden,), 0.25))


def test_missing_linear_weight_uses_init_or_pipeline_placeholder(tmp_path):
    from types import SimpleNamespace
    from safetensors.torch import save_file

    tp = _tp()
    from unsloth.models import fsdp2_load

    class Model(nn.Linear):
        _keys_to_ignore_on_load_missing = [r"^weight$"]

        def _init_weights(self, module):
            nn.init.constant_(module.weight, 0.25)

    save_file({"bias": torch.ones(4)}, str(tmp_path / "model.safetensors"))
    mesh = SimpleNamespace(size = lambda: 2, get_local_rank = lambda: 0, mesh = torch.arange(2))
    model = Model(4, 4, device = "meta")
    fsdp2_load._materialize(model, str(tmp_path), {}, mesh, None, torch.device("cpu"))
    assert torch.equal(model.weight, torch.full((4, 4), 0.25))
    assert torch.equal(model.bias, torch.ones(4))

    placeholder = nn.Parameter(torch.empty(0))
    model = Model(4, 4, device = "meta")
    tp._fill_from_checkpoint(
        model,
        str(tmp_path),
        {},
        torch.device("cpu"),
        lambda old, reader, key: placeholder if key is None else None,
        stacked_experts = True,
    )
    assert model.weight is placeholder


def test_unresolvable_chunk_targets_refused_before_reads(monkeypatch):
    import pytest
    import transformers.conversion_mapping as mapping
    import transformers.core_model_loading as loading

    tp = _tp()
    converter = loading.WeightConverter(
        source_patterns = ["attn.qkv"],
        target_patterns = ["attn.q_proj", "attn.k_proj", "attn.v_proj"],
        operations = [loading.Chunk(dim = 0)],
    )
    monkeypatch.setattr(mapping, "get_model_conversion_mapping", lambda *a, **kw: [converter])
    monkeypatch.setattr(
        loading, "rename_source_key", lambda *a: ("renamed.weight", converter.source_patterns[0])
    )
    with pytest.raises(tp._TensorByTensorUnsupported, match = "cannot resolve all.*renamed.weight"):
        tp._checkpoint_aliases(_TinyVisionModel(4), {"attn.qkv.weight": None}, stacked_experts = True)
