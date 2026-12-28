# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The fake LoRATarget and LoKrLinear classes copy mflux 0.24.0's (identical in 0.22.0)."""

from __future__ import annotations

import json
import math
import struct
import sys
import types
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import pytest

from core.inference import mlx_diffusion_backend as mb


@dataclass
class LoRATarget:
    model_path: str
    possible_up_patterns: List[str]
    possible_down_patterns: List[str]
    possible_alpha_patterns: List[str] = field(default_factory = list)
    possible_lokr_w1_patterns: List[str] = field(default_factory = list)
    possible_lokr_w2_patterns: List[str] = field(default_factory = list)
    possible_dora_scale_patterns: List[str] = field(default_factory = list)
    up_transform: Optional[Callable] = None
    down_transform: Optional[Callable] = None
    lokr_w1_transform: Optional[Callable] = None
    lokr_w2_transform: Optional[Callable] = None
    possible_diff_patterns: List[str] = field(default_factory = list)
    possible_diff_b_patterns: List[str] = field(default_factory = list)


class _Shape:
    def __init__(self, *shape):
        self.shape = tuple(shape)


class QuantizedLinear:
    def __init__(self, out_dims, in_dims, bits):
        self.weight = _Shape(out_dims, in_dims * bits // 32)
        self.bits = bits


class Linear:
    def __init__(self, out_dims, in_dims):
        self.weight = _Shape(out_dims, in_dims)


def _lokr_class():
    class LoKrLinear:
        @staticmethod
        def from_linear(
            linear,
            lokr_w1,
            lokr_w2,
            dora_scale = None,
            scale = 1.0,
        ):
            output_dims, input_dims = linear.weight.shape
            if isinstance(linear, QuantizedLinear):
                input_dims *= 32 // linear.bits

            return LoKrLinear(
                linear = linear,
                output_dims = output_dims,
                input_dims = input_dims,
                lokr_w1 = lokr_w1,
                lokr_w2 = lokr_w2,
                dora_scale = dora_scale,
                scale = scale,
            )

        def __init__(
            self,
            linear,
            output_dims,
            input_dims,
            lokr_w1,
            lokr_w2,
            dora_scale = None,
            scale = 1.0,
        ):
            self.linear = linear
            self.output_dims = output_dims
            self.input_dims = input_dims
            self.scale = scale
            if output_dims * input_dims != math.prod(lokr_w1.shape) * math.prod(lokr_w2.shape):
                raise ValueError(
                    "LoKr Kronecker product does not match target linear weight shape: "
                    f"target=({output_dims}, {input_dims})"
                )

    return LoKrLinear


def _write_safetensors(path, names):
    header = {
        name: {"dtype": "F32", "shape": [1], "data_offsets": [4 * i, 4 * i + 4]}
        for i, name in enumerate(names)
    }
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * (4 * len(names)))
    return str(path)


def _layer_target(stem_path):
    prefixes = ("diffusion_model.", "transformer.", "")
    up = [
        f"{p}{stem_path}.{n}.{s}"
        for p in prefixes
        for n in ("lora_B", "lora_up")
        for s in ("weight", "default.weight")
    ]
    kohya = "lora_unet_" + stem_path.replace(".", "_")
    up += [f"{kohya}.lora_up.weight", f"{kohya}.lora_up.default.weight"]
    return LoRATarget(
        model_path = stem_path,
        possible_up_patterns = up,
        possible_down_patterns = [
            u.replace("lora_B", "lora_A").replace("lora_up", "lora_down") for u in up
        ],
        possible_alpha_patterns = [f"{p}{stem_path}.alpha" for p in prefixes] + [f"{kohya}.alpha"],
    )


def _mapping():
    return [
        _layer_target("layers.{block}.attention.to_q"),
        LoRATarget(  # a global target: mflux gives it no alpha patterns
            model_path = "cap_embedder.1",
            possible_up_patterns = [
                "diffusion_model.cap_embedder.1.lora_B.weight",
                "transformer.cap_embedder.1.lora_B.default.weight",
            ],
            possible_down_patterns = [
                "diffusion_model.cap_embedder.1.lora_A.weight",
                "transformer.cap_embedder.1.lora_A.default.weight",
            ],
        ),
        LoRATarget(  # the fused attention.qkv split: a Kronecker factor does not split by rows this way
            model_path = "layers.{block}.attention.to_k",
            possible_up_patterns = ["diffusion_model.layers.{block}.attention.qkv.lora_up.weight"],
            possible_down_patterns = [
                "diffusion_model.layers.{block}.attention.qkv.lora_down.weight"
            ],
            possible_alpha_patterns = ["diffusion_model.layers.{block}.attention.qkv.alpha"],
            up_transform = lambda w: w,
        ),
        LoRATarget(  # a ComfyUI diff-only target
            model_path = "layers.{block}.attention_norm1",
            possible_up_patterns = [],
            possible_down_patterns = [],
            possible_diff_patterns = ["diffusion_model.layers.{block}.attention_norm1.diff"],
        ),
    ]


def test_adapter_has_lokr_reads_the_header(tmp_path):
    lokr = _write_safetensors(
        tmp_path / "lokr.safetensors",
        [
            "diffusion_model.layers.0.attention.to_q.lokr_w1",
            "diffusion_model.layers.0.attention.to_q.lokr_w2",
            "diffusion_model.layers.0.attention.to_q.alpha",
        ],
    )
    decomposed = _write_safetensors(
        tmp_path / "dec.safetensors", ["lycoris_layers_0_attention_to_q.lokr_w2_a"]
    )
    lora = _write_safetensors(
        tmp_path / "lora.safetensors",
        [
            "diffusion_model.layers.0.attention.to_q.lora_A.weight",
            "diffusion_model.layers.0.attention.to_q.lora_B.weight",
        ],
    )
    assert mb.adapter_has_lokr(lokr) is True
    assert mb.adapter_has_lokr(decomposed) is True
    assert mb.adapter_has_lokr(lora) is False


def test_with_lokr_patterns_adds_lokr_and_alpha_at_each_lora_stem():
    stock = _mapping()
    out = mb.with_lokr_patterns(stock)
    assert len(out) == len(stock)
    q, cap, qkv, norm = out
    assert "diffusion_model.layers.{block}.attention.to_q.lokr_w1" in q.possible_lokr_w1_patterns
    assert "transformer.layers.{block}.attention.to_q.lokr_w2" in q.possible_lokr_w2_patterns
    assert "layers.{block}.attention.to_q.lokr_w1" in q.possible_lokr_w1_patterns
    assert "lora_unet_layers_{block}_attention_to_q.lokr_w1" in q.possible_lokr_w1_patterns
    assert "lycoris_layers_{block}_attention_to_q.lokr_w2" in q.possible_lokr_w2_patterns
    assert "lycoris__layers_{block}_attention_to_q.lokr_w1" in q.possible_lokr_w1_patterns
    assert len(q.possible_lokr_w1_patterns) == len(set(q.possible_lokr_w1_patterns)) == 6
    assert "lycoris_layers_{block}_attention_to_q.alpha" in q.possible_alpha_patterns
    assert len(q.possible_alpha_patterns) == len(set(q.possible_alpha_patterns))
    # A global target gets alpha too: rebuild_lokr_factors scales a decomposed factor by alpha / dim.
    assert cap.possible_lokr_w1_patterns == [
        "diffusion_model.cap_embedder.1.lokr_w1",
        "lycoris_cap_embedder_1.lokr_w1",
        "lycoris__cap_embedder_1.lokr_w1",
        "transformer.cap_embedder.1.lokr_w1",
    ]
    assert cap.possible_alpha_patterns == [
        "diffusion_model.cap_embedder.1.alpha",
        "lycoris_cap_embedder_1.alpha",
        "lycoris__cap_embedder_1.alpha",
        "transformer.cap_embedder.1.alpha",
    ]
    assert all(not t.possible_dora_scale_patterns for t in out)
    assert qkv is stock[2] and norm is stock[3]
    # The LoRA patterns, and the stock targets themselves, are untouched.
    assert q.possible_up_patterns == stock[0].possible_up_patterns
    assert q.possible_down_patterns == stock[0].possible_down_patterns
    assert stock[0].possible_lokr_w1_patterns == [] and stock[1].possible_alpha_patterns == []


def _lokr_layer(prefix):
    return [f"{prefix}.lokr_w1", f"{prefix}.lokr_w2", f"{prefix}.alpha"]


def test_check_lokr_adapter_accepts_every_named_layout(tmp_path):
    keys = (
        _lokr_layer("diffusion_model.layers.0.attention.to_q")
        + _lokr_layer("lycoris__layers_1_attention_to_q")
        + _lokr_layer("lycoris_layers_2_attention_to_q")
        + _lokr_layer("lora_unet_layers_3_attention_to_q")
        + [
            "lycoris_cap_embedder_1.lokr_w1_a",
            "lycoris_cap_embedder_1.lokr_w1_b",
            "lycoris_cap_embedder_1.lokr_w2_a",
            "lycoris_cap_embedder_1.lokr_w2_b",
            "lycoris_cap_embedder_1.alpha",
            "diffusion_model.layers.0.attention_norm1.diff",
            "diffusion_model.layers.10.attention.to_q.lora_A.weight",
            "diffusion_model.layers.10.attention.to_q.lora_B.weight",
        ]
    )
    path = _write_safetensors(tmp_path / "lokr.safetensors", keys)
    mb.check_lokr_adapter(path, mb.with_lokr_patterns(_mapping()))
    lora = _write_safetensors(
        tmp_path / "lora.safetensors",
        [
            "diffusion_model.layers.0.attention.to_q.lora_A.weight",
            "diffusion_model.layers.0.attention.to_q.lora_B.weight",
            "diffusion_model.layers.0.attention.to_q.dora_scale",
            "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
        ],
    )
    mb.check_lokr_adapter(lora, mb.with_lokr_patterns(_mapping()))


@pytest.mark.parametrize(
    "extra, match",
    [
        (["diffusion_model.layers.0.attention.to_q.dora_scale"], "DoRA"),
        (["lycoris_layers_1_attention_to_q.dora_scale"], "DoRA"),
        (_lokr_layer("diffusion_model.layers.1.attention.qkv"), "fused attention.qkv"),
        (_lokr_layer("lycoris_layers_1_attention_qkv"), "fused attention.qkv"),
        (["diffusion_model.layers.1.attention.qkv.lokr_w2_a"], "fused attention.qkv"),
        (_lokr_layer("diffusion_model.layers.1.attention.to_z"), "name no layer"),
        (_lokr_layer("lycoris_te_text_model_layers_0_mlp_fc1"), "name no layer"),
        (["diffusion_model.layers.01.attention.to_q.lokr_w1"], "name no layer"),
        (["diffusion_model.cap_embedder.1.lokr_t2"], None),
    ],
)
def test_check_lokr_adapter_refuses_a_part_applied_file(tmp_path, extra, match):
    keys = _lokr_layer("diffusion_model.layers.0.attention.to_q") + _lokr_layer(
        "lycoris_layers_2_attention_to_q"
    )
    path = _write_safetensors(tmp_path / "lokr.safetensors", keys + extra)
    mapping = mb.with_lokr_patterns(_mapping())
    if match is None:
        mb.check_lokr_adapter(path, mapping)
        return
    with pytest.raises(ValueError, match = match):
        mb.check_lokr_adapter(path, mapping)


def test_with_lokr_patterns_keeps_a_target_that_already_has_lokr():
    target = _layer_target("layers.{block}.attention.to_q")
    target.possible_lokr_w1_patterns = ["own.lokr_w1"]
    target.possible_lokr_w2_patterns = ["own.lokr_w2"]
    assert mb.with_lokr_patterns([target])[0] is target


@pytest.mark.parametrize("bits", [5, 6, 3])
def test_exact_lokr_width_sizes_odd_bit_layers_by_their_real_width(bits):
    lokr_cls = _lokr_class()
    original = lokr_cls.__dict__["from_linear"]
    linear = QuantizedLinear(3840, 3840, bits)
    w1, w2 = _Shape(4, 4), _Shape(960, 960)
    with pytest.raises(ValueError, match = "does not match"):
        lokr_cls.from_linear(linear, lokr_w1 = w1, lokr_w2 = w2, dora_scale = None, scale = 1.0)
    with mb.exact_lokr_width(lokr_cls, QuantizedLinear) as engaged:
        assert engaged is True
        layer = lokr_cls.from_linear(linear, lokr_w1 = w1, lokr_w2 = w2, dora_scale = None, scale = 0.5)
    assert (layer.output_dims, layer.input_dims, layer.scale) == (3840, 3840, 0.5)
    assert layer.linear is linear
    assert lokr_cls.__dict__["from_linear"] is original


@pytest.mark.parametrize(
    "make",
    [
        lambda: QuantizedLinear(3840, 3840, 4),
        lambda: QuantizedLinear(3840, 3840, 8),
        lambda: Linear(3840, 3840),
    ],
)
def test_exact_lokr_width_matches_mflux_where_it_was_right(make):
    lokr_cls = _lokr_class()
    w1, w2 = _Shape(4, 4), _Shape(960, 960)
    stock = lokr_cls.from_linear(make(), lokr_w1 = w1, lokr_w2 = w2)
    with mb.exact_lokr_width(lokr_cls, QuantizedLinear):
        patched = lokr_cls.from_linear(make(), lokr_w1 = w1, lokr_w2 = w2)
    assert (
        (patched.output_dims, patched.input_dims)
        == (stock.output_dims, stock.input_dims)
        == (3840, 3840)
    )


def test_exact_lokr_width_restores_on_error_and_skips_another_layout():
    lokr_cls = _lokr_class()
    original = lokr_cls.__dict__["from_linear"]
    with pytest.raises(RuntimeError):
        with mb.exact_lokr_width(lokr_cls, QuantizedLinear):
            raise RuntimeError("load failed")
    assert lokr_cls.__dict__["from_linear"] is original

    class Other:
        @staticmethod
        def from_linear(linear, w1, w2):
            return None

        def __init__(self, linear, shape):
            pass

    other_original = Other.__dict__["from_linear"]
    with mb.exact_lokr_width(Other, QuantizedLinear) as engaged:
        assert engaged is False
        assert Other.__dict__["from_linear"] is other_original


@pytest.fixture
def fake_mflux(monkeypatch):
    """mlx / mflux modules MfluxRuntime.apply_loras imports, recording each loader call."""
    lokr_cls = _lokr_class()
    stock_mapping = _mapping()
    calls = []

    class LoRALoader:
        @staticmethod
        def load_and_apply_lora(*, lora_mapping, transformer, lora_paths, lora_scales, bake_lora):
            patched = lokr_cls.__dict__["from_linear"]
            calls.append(
                {
                    "mapping": lora_mapping,
                    "paths": lora_paths,
                    "scales": lora_scales,
                    "bake": bake_lora,
                    "width_patched": patched is not original_from_linear,
                    "layer": lokr_cls.from_linear(
                        QuantizedLinear(3840, 3840, 5),
                        lokr_w1 = _Shape(4, 4),
                        lokr_w2 = _Shape(960, 960),
                    )
                    if patched is not original_from_linear
                    else None,
                }
            )

    original_from_linear = lokr_cls.__dict__["from_linear"]

    class ZImageLoRAMapping:
        @staticmethod
        def get_mapping():
            return stock_mapping

    def module(name, **attrs):
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    mx = module("mlx.core", eval = lambda *a, **k: None)
    nn = module("mlx.nn", QuantizedLinear = QuantizedLinear)
    module("mlx", core = mx, nn = nn)
    module("mflux")
    module("mflux.models.common.lora.mapping.lora_loader", LoRALoader = LoRALoader)
    module("mflux.models.z_image.weights.z_image_lora_mapping", ZImageLoRAMapping = ZImageLoRAMapping)
    module("mflux.models.common.lora.layer.linear_lokr_layer", LoKrLinear = lokr_cls)
    monkeypatch.setattr(mb.MfluxRuntime, "strip_loras", lambda self, model: None)
    return types.SimpleNamespace(
        calls = calls, stock = stock_mapping, lokr_cls = lokr_cls, original = original_from_linear
    )


def _model():
    transformer = types.SimpleNamespace(parameters = lambda: {})
    return types.SimpleNamespace(transformer = transformer)


def test_apply_loras_plain_lora_keeps_the_stock_mapping(fake_mflux, tmp_path):
    lora = _write_safetensors(
        tmp_path / "lora.safetensors", ["diffusion_model.layers.0.attention.to_q.lora_A.weight"]
    )
    mb.MfluxRuntime.__new__(mb.MfluxRuntime).apply_loras(_model(), [(lora, 0.8)])
    (call,) = fake_mflux.calls
    assert call["mapping"] is fake_mflux.stock
    assert call["width_patched"] is False
    assert (call["paths"], call["scales"], call["bake"]) == ([lora], [0.8], False)


def _pair(
    stem,
    down = "lora_down.weight",
    up = "lora_up.weight",
):
    return [f"{stem}.{down}", f"{stem}.{up}", f"{stem}.alpha"]


def _slots(targets, key):
    """(module, matrix) pairs mflux fills from this tensor: _match_pattern of its LoRALoader, for block 7."""
    fields = {
        "up": "possible_up_patterns",
        "down": "possible_down_patterns",
        "alpha": "possible_alpha_patterns",
    }
    return sorted(
        (target.model_path.replace("{block}", "7"), slot)
        for target in targets
        for slot, field in fields.items()
        if any(
            key in (name, name.removesuffix(".weight"))
            for name in (pattern.replace("{block}", "7") for pattern in getattr(target, field))
        )
    )


@pytest.mark.parametrize(
    "stem, down, up, layer",
    [
        ("diffusion_model.layers.7.attention.qkv", "lora_A.weight", "lora_B.weight", "to_k"),
        ("diffusion_model.layers.7.attention.qkv", "lora_A", "lora_B", "to_k"),
        ("transformer.layers.7.attention.qkv", "lora_A.weight", "lora_B.weight", "to_k"),
        ("lora_unet_layers_7_attention_qkv", "lora_down.weight", "lora_up.weight", "to_k"),
        ("lora_unet__layers_7_attention_to_q", "lora_down.weight", "lora_up.weight", "to_q"),
        ("base_model.model.layers.7.attention.to_q", "lora_A.weight", "lora_B.weight", "to_q"),
        ("transformer.layers.7.attention.to_q", "lora.down.weight", "lora.up.weight", "to_q"),
        ("lycoris_layers_7_attention_to_q", "lora_down.weight", "lora_up.weight", "to_q"),
    ],
)
def test_a_layer_in_another_spelling_reaches_its_module(stem, down, up, layer):
    stock, keys = _mapping(), _pair(stem, down, up)
    assert not any(_slots(stock, key) for key in keys if not key.endswith("alpha"))
    targets = mb.with_published_names(stock, keys)
    module = f"layers.7.attention.{layer}"
    assert [_slots(targets, key) for key in keys] == [
        [(module, "down")],
        [(module, "up")],
        [(module, "alpha")],
    ]


def test_names_mflux_knows_keep_the_stock_mapping():
    stock = _mapping()
    keys = _pair("transformer.layers.7.attention.to_q", "lora_A", "lora_B.default.weight")
    assert mb.with_published_names(stock, keys) is stock
    assert stock[0].possible_up_patterns == _mapping()[0].possible_up_patterns


def test_a_file_with_every_layer_twice_fills_each_module_once():
    known, double = "lora_unet_layers_7_attention_to_q", "lora_unet__layers_7_attention_to_q"
    keys = _pair(known) + _pair(double) + _pair("lora_unet_layers_7_attention_qkv")
    targets = mb.with_published_names(_mapping(), keys)
    slots = [slot for key in keys for slot in _slots(targets, key)]
    assert len(slots) == len(set(slots)) == 6
    assert all(_slots(targets, key) for key in _pair(known))


def test_other_tensors_reach_no_module():
    keys = [
        "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
        *_pair("transformer.transformer_blocks.7.attn.to_q"),
        *_pair("layers.7.proj.ffn_down"),
    ]
    targets = mb.with_published_names(_mapping(), keys)
    assert not any(_slots(targets, key) for key in keys)


def test_two_loras_in_two_spellings_get_a_mapping_each(fake_mflux, tmp_path):
    names = (
        _pair("transformer.layers.7.attention.to_q"),
        _pair("lora_unet__layers_7_attention_to_q"),
    )
    files = [
        _write_safetensors(tmp_path / f"{i}.safetensors", keys) for i, keys in enumerate(names)
    ]
    mb.MfluxRuntime.__new__(mb.MfluxRuntime).apply_loras(_model(), [(f, 0.5) for f in files])
    first, second = fake_mflux.calls
    assert first["mapping"] is fake_mflux.stock
    assert _slots(second["mapping"], names[1][0]) == [("layers.7.attention.to_q", "down")]


@pytest.mark.parametrize(
    "extra, reason",
    [
        ("transformer.layers.7.attention.to_q.dora_scale", "DoRA adapter, which the MLX engine"),
        ("diffusion_model.transformer_blocks.3.attn.to_q.lora_A.weight", "made for another model"),
        ("transformer.cap_embedder.1.weight", "replaces a whole layer .* the MLX engine"),
    ],
)
def test_a_lora_mflux_would_half_apply_is_refused(fake_mflux, tmp_path, extra, reason):
    path = _write_safetensors(
        tmp_path / "a.safetensors", [*_pair("transformer.layers.7.attention.to_q"), extra]
    )
    with pytest.raises(ValueError, match = f"a.safetensors .*{reason}"):
        mb.MfluxRuntime.__new__(mb.MfluxRuntime).apply_loras(_model(), [(path, 1.0)])
    assert not fake_mflux.calls


def test_apply_loras_lokr_gets_lokr_patterns_and_exact_width(fake_mflux, tmp_path):
    lora = _write_safetensors(
        tmp_path / "lora.safetensors", ["diffusion_model.layers.0.attention.to_q.lora_A.weight"]
    )
    lokr = _write_safetensors(
        tmp_path / "lokr.safetensors", ["diffusion_model.layers.0.attention.to_q.lokr_w1"]
    )
    mb.MfluxRuntime.__new__(mb.MfluxRuntime).apply_loras(_model(), [(lora, 1.0), (lokr, 0.6)])
    plain, call = fake_mflux.calls
    assert call["mapping"] is not fake_mflux.stock
    assert (
        "diffusion_model.layers.{block}.attention.to_q.lokr_w1"
        in call["mapping"][0].possible_lokr_w1_patterns
    )
    assert call["width_patched"] is True
    assert (call["layer"].output_dims, call["layer"].input_dims) == (3840, 3840)
    assert (plain["paths"], plain["scales"]) == ([lora], [1.0])
    assert (call["paths"], call["scales"]) == ([lokr], [0.6])
    assert fake_mflux.lokr_cls.__dict__["from_linear"] is fake_mflux.original


def test_apply_loras_restores_sizing_when_the_loader_raises(fake_mflux, tmp_path, monkeypatch):
    lokr = _write_safetensors(
        tmp_path / "lokr.safetensors", ["diffusion_model.layers.0.attention.to_q.lokr_w1"]
    )
    stripped = []
    monkeypatch.setattr(mb.MfluxRuntime, "strip_loras", lambda self, model: stripped.append(model))
    loader = sys.modules["mflux.models.common.lora.mapping.lora_loader"].LoRALoader

    def boom(**kwargs):
        raise ValueError("1 of the 1 layers could not be applied")

    monkeypatch.setattr(loader, "load_and_apply_lora", staticmethod(boom))
    model = _model()
    with pytest.raises(ValueError, match = "could not be applied"):
        mb.MfluxRuntime.__new__(mb.MfluxRuntime).apply_loras(model, [(lokr, 1.0)])
    assert fake_mflux.lokr_cls.__dict__["from_linear"] is fake_mflux.original
    assert stripped == [model, model]


@pytest.mark.parametrize(
    "keys, match",
    [
        (
            _lokr_layer("diffusion_model.layers.0.attention.to_q")
            + ["diffusion_model.layers.0.attention.to_q.dora_scale"],
            "DoRA",
        ),
        (
            _lokr_layer("diffusion_model.layers.0.attention.to_q")
            + _lokr_layer("diffusion_model.layers.0.attention.qkv"),
            "fused attention.qkv",
        ),
        (
            _lokr_layer("lycoris_layers_0_attention_to_q") + _lokr_layer("lycoris_unknown_module"),
            "name no layer",
        ),
    ],
)
def test_apply_loras_refuses_a_part_applied_lokr_before_loading(
    fake_mflux, tmp_path, monkeypatch, keys, match
):
    lora = _write_safetensors(
        tmp_path / "lora.safetensors", ["diffusion_model.layers.0.attention.to_q.lora_A.weight"]
    )
    lokr = _write_safetensors(tmp_path / "lokr.safetensors", keys)
    stripped = []
    monkeypatch.setattr(mb.MfluxRuntime, "strip_loras", lambda self, model: stripped.append(model))
    model = _model()
    with pytest.raises(ValueError, match = match):
        mb.MfluxRuntime.__new__(mb.MfluxRuntime).apply_loras(model, [(lora, 1.0), (lokr, 0.6)])
    assert fake_mflux.calls == []
    assert stripped == [model, model]
    assert fake_mflux.lokr_cls.__dict__["from_linear"] is fake_mflux.original
