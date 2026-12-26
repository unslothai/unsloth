# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib
import importlib.metadata
import importlib.util
import inspect
import sys
import types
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
    values = _values(torch.bfloat16).float()
    up, down = torch.tensor(float("inf")), torch.tensor(float("-inf"))
    noise = torch.randn(1 << 20, generator = torch.Generator().manual_seed(0)) * 3
    return torch.cat([values, torch.nextafter(values, up), torch.nextafter(values, down), noise])


def _original():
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
    [
        ("0.10.2", True),
        ("0.14.0.1", True),
        ("0.17.1", True),
        ("0.9.4", False),
        ("0.21.0", True),
        ("0.22.0", False),
    ],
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


def _search(
    observed,
    args,
    maxshrink,
    patience,
    grid = 1.0,
    importance_weights = None,
):
    """Like llm-compressor's: it changes `args` while it works."""
    before, args.strategy = args.strategy, "token"
    seen = observed.shape[1]
    low, high = observed.amin((0, -1)), observed.amax((0, -1)) * maxshrink
    assert args.strategy == "token"
    args.strategy = before
    args.calls.append(seen)
    return low, high


class _Args:
    def __init__(self, calls):
        self.strategy, self.calls = "tensor_group", calls

    def model_copy(self):
        return _Args(self.calls)


def test_the_scales_are_searched_in_pieces(monkeypatch):
    observers, mse = types.ModuleType("observers"), types.ModuleType("mse")
    observers.mse, mse._grid_search_observer = mse, _search
    monkeypatch.setitem(sys.modules, "llmcompressor", types.ModuleType("llmcompressor"))
    monkeypatch.setitem(sys.modules, "llmcompressor.observers", observers)
    monkeypatch.setitem(sys.modules, "llmcompressor.observers.mse", mse)
    assert child._search_scales_in_pieces()
    threads = torch.get_num_threads()
    weight = torch.randn(1, 700, 64, 16)
    want = _search(weight, _Args([]), 0.5, 0)
    args = _Args([])
    got = mse._grid_search_observer(weight, args, 0.5, patience = 0)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert len(args.calls) == 6 and sum(args.calls) == 700 and args.strategy == "tensor_group"
    assert torch.get_num_threads() == threads
    # A search that stops early, one with weights of its own and a small one stay whole.
    for tensor, kwargs in (
        (weight, {"patience": 5}),
        (weight, {"patience": 0, "importance_weights": weight}),
        (weight[:, :90], {"patience": 0}),
    ):
        args = _Args([])
        mse._grid_search_observer(tensor, args, 0.5, **kwargs)
        assert args.calls == [tensor.shape[1]]
    del mse._grid_search_observer
    assert not child._search_scales_in_pieces()


def test_the_real_search_gives_the_same_scales(monkeypatch):
    try:
        from llmcompressor.observers import mse
    except (ImportError, NotImplementedError):
        pytest.skip("llm-compressor is missing, or cannot be imported beside the Triton stub")
    if not hasattr(mse, "_grid_search_observer"):
        pytest.skip("this llm-compressor has another search")
    from compressed_tensors.quantization import preset_name_to_scheme

    search = getattr(mse._grid_search_observer, "whole", mse._grid_search_observer)
    monkeypatch.setattr(mse, "_grid_search_observer", search)
    args = preset_name_to_scheme("NVFP4A16", ["Linear"]).weights
    weight = (torch.randn(1, 200, 64, 16) * 0.02).to(torch.bfloat16)
    before = args.model_copy()
    call = dict(observed = weight, args = args, maxshrink = 0.55, patience = 0, grid = 20.0, norm = 3.0)
    if "triton_error_buffer" in inspect.signature(search).parameters:
        call["triton_error_buffer"] = 0.0
    want = search(**call)
    assert child._search_scales_in_pieces()
    got = mse._grid_search_observer(**call)
    assert all(torch.equal(a, b) for a, b in zip(got, want)) and args == before
