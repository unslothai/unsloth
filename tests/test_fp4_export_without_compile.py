# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The FP4 export rounds and packs without torch.compile, to the same bytes as compressed-tensors."""

import importlib
import importlib.metadata
import importlib.util
from pathlib import Path

import pytest
import torch

FILE = Path(__file__).resolve().parents[1] / "unsloth" / "_compressed_quantize.py"
spec = importlib.util.spec_from_file_location("compressed_quantize_child", FILE)
child = importlib.util.module_from_spec(spec)
spec.loader.exec_module(child)

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _bytes(x):
    return x.contiguous().view(torch.uint8)


def _cast(x):
    # What compressed-tensors does, value by value.
    sign, x = torch.sign(x), torch.abs(x)
    x[(x >= 0.0) & (x <= 0.25)] = 0.0
    x[(x > 0.25) & (x < 0.75)] = 0.5
    x[(x >= 0.75) & (x <= 1.25)] = 1.0
    x[(x > 1.25) & (x < 1.75)] = 1.5
    x[(x >= 1.75) & (x <= 2.5)] = 2.0
    x[(x > 2.5) & (x < 3.5)] = 3.0
    x[(x >= 3.5) & (x <= 5.0)] = 4.0
    x[x > 5.0] = 6.0
    return x * sign


def _pack(x):
    codes = torch.abs(x.abs().unsqueeze(-1) - torch.tensor(FP4, dtype = x.dtype)).argmin(-1)
    codes = (codes + (torch.signbit(x).long() << 3)).reshape(-1, 2)
    return (codes[:, 0] | (codes[:, 1] << 4)).to(torch.uint8).reshape(len(x), -1)


def _values(dtype):
    if dtype != torch.float32:
        return torch.arange(-32768, 32768).to(torch.int16).view(dtype)
    # Around every value a 16-bit float can hold, so around every tie, then values of all sizes.
    values = _values(torch.bfloat16).float()
    up, down = torch.tensor(float("inf")), torch.tensor(float("-inf"))
    noise = torch.randn(1 << 20, generator = torch.Generator().manual_seed(0)) * 3
    return torch.cat([values, torch.nextafter(values, up), torch.nextafter(values, down), noise])


def _original():
    """The two functions of the installed compressed-tensors, or None."""
    pytest.importorskip("compressed_tensors")
    from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA

    cast = FP4_E2M1_DATA.cast_to_fp4
    for name in (
        "nvfp4.helpers",
        "quantized_compressors.fp4_quantized",
        "quantized_compressors.nvfp4_quantized",
    ):
        try:
            module = importlib.import_module("compressed_tensors.compressors." + name)
            pack = module.pack_fp4_to_uint8
            break
        except (ImportError, AttributeError):
            continue
    return [getattr(f, "_torchdynamo_orig_callable", f) for f in (cast, pack)]


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rounding_gives_the_same_bytes(dtype, installed):
    cast = _original()[0] if installed else _cast
    x = _values(dtype)
    assert x.isnan().any() and x.isinf().any() and (torch.signbit(x) & (x == 0)).any()
    before = x.clone()
    assert torch.equal(_bytes(child._cast_to_fp4(x)), _bytes(cast(x.clone())))
    assert torch.equal(_bytes(x), _bytes(before))


def test_rounding_keeps_shape_and_layout():
    x = torch.randn(6, 5, 16) * 3
    assert torch.equal(child._cast_to_fp4(x), _cast(x.clone()))
    x = x.transpose(0, 2)
    assert torch.equal(child._cast_to_fp4(x), _cast(x.clone()))
    assert child._cast_to_fp4(x[:0]).shape == (0, 5, 6)


def test_pieces_do_not_change_the_result(monkeypatch):
    x = torch.randn(37, 48, generator = torch.Generator().manual_seed(0)) * 3
    monkeypatch.setattr(child, "_fp4_piece", lambda x: 100)
    rounded = child._cast_to_fp4(x)
    assert torch.equal(rounded, _cast(x.clone()))
    assert torch.equal(child._pack_fp4_to_uint8(rounded), _pack(rounded))


@pytest.mark.parametrize("installed", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_packing_gives_the_same_bytes(dtype, installed):
    pack = _original()[1] if installed else _pack
    x = torch.tensor(FP4 + [float("nan"), float("inf")], dtype = dtype)
    x = torch.cat([x, -x])
    pairs = torch.cartesian_prod(x, x)
    assert torch.equal(child._pack_fp4_to_uint8(pairs), pack(pairs))
    assert torch.equal(child._pack_fp4_to_uint8(pairs.reshape(4, -1)), pack(pairs.reshape(4, -1)))
    assert child._pack_fp4_to_uint8(pairs[:0]).shape == (0, 1)
    with pytest.raises(ValueError):
        child._pack_fp4_to_uint8(torch.zeros(2, 3))


def _export(scheme):
    from compressed_tensors.compressors import ModelCompressor
    from compressed_tensors.quantization import (
        QuantizationConfig,
        QuantizationStatus,
        apply_quantization_config,
        preset_name_to_scheme,
    )

    model = torch.nn.Sequential(torch.nn.Linear(64, 32, bias = False))
    generator = torch.Generator().manual_seed(0)
    model[0].weight.data = torch.randn(32, 64, generator = generator).to(torch.bfloat16)
    config = QuantizationConfig(
        config_groups = {"g": preset_name_to_scheme(scheme, ["Linear"])},
        quantization_status = QuantizationStatus.FROZEN,
    )
    apply_quantization_config(model, config)
    args = model[0].quantization_scheme.weights
    groups = model[0].weight.float().reshape(32, -1, args.group_size)
    scale = groups.abs().amax(-1) / 6
    model[0].weight_scale.data = (2.0 ** scale.log2().ceil()).to(model[0].weight_scale.dtype)
    if hasattr(model[0], "weight_global_scale"):
        model[0].weight_global_scale.data.fill_(1.0)
    ModelCompressor.from_pretrained_model(model).compress_model(model)
    return {name: _bytes(value) for name, value in model.state_dict().items()}


@pytest.fixture
def restore():
    pytest.importorskip("compressed_tensors")
    from compressed_tensors.quantization.quant_args import FP4_E2M1_DATA

    saved = [(FP4_E2M1_DATA, "cast_to_fp4", FP4_E2M1_DATA.__dict__["cast_to_fp4"])]
    for name in (
        "nvfp4.base",
        "quantized_compressors.fp4_quantized",
        "quantized_compressors.nvfp4_quantized",
    ):
        try:
            module = importlib.import_module("compressed_tensors.compressors." + name)
        except ImportError:
            continue
        if hasattr(module, "pack_fp4_to_uint8"):
            saved.append((module, "pack_fp4_to_uint8", module.pack_fp4_to_uint8))
    if len(saved) == 1:
        pytest.skip("this compressed-tensors has no function to replace, and does not need it")
    yield FP4_E2M1_DATA
    for owner, name, value in saved:
        setattr(owner, name, value)


@pytest.mark.parametrize("scheme", ["NVFP4A16", "MXFP4"])
def test_a_compressed_layer_has_the_same_bytes(scheme, restore, monkeypatch):
    pytest.importorskip("compressed_tensors.compressors.nvfp4.base")
    from compressed_tensors.quantization import is_preset_scheme

    if not is_preset_scheme(scheme):
        pytest.skip(f"no {scheme} in this compressed-tensors")
    # Not compiled: that needs a C++ compiler, which Windows often lacks.
    restore.cast_to_fp4 = staticmethod(_original()[0])
    before = _export(scheme)
    # The newest releases do not need the replacement, but the layer must come out the same there too.
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.17.1")
    calls = []
    pack = child._pack_fp4_to_uint8
    monkeypatch.setattr(child, "_pack_fp4_to_uint8", lambda x: calls.append(1) or pack(x))
    assert child._use_plain_fp4_helpers()
    after = _export(scheme)
    assert calls and before.keys() == after.keys()
    assert all(torch.equal(before[name], after[name]) for name in before)


@pytest.mark.parametrize(
    "release, replaced",
    [("0.10.2", True), ("0.14.0.1", True), ("0.17.1", True), ("0.9.4", False), ("0.18.0", False)],
)
def test_only_compared_versions_are_changed(release, replaced, restore, monkeypatch):
    original = restore.__dict__["cast_to_fp4"]
    monkeypatch.setattr(importlib.metadata, "version", lambda name: release)
    monkeypatch.setenv("UNSLOTH_FAST_FP4_EXPORT", "0")
    assert not child._use_plain_fp4_helpers()
    assert restore.__dict__["cast_to_fp4"] is original
    monkeypatch.delenv("UNSLOTH_FAST_FP4_EXPORT")
    assert child._use_plain_fp4_helpers() is replaced
    assert (restore.__dict__["cast_to_fp4"] is original) is not replaced
