# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import math
import types

import pytest
import torch

from unsloth.kernels import int8_lora
from unsloth.kernels.fp4_quantize import fp4_quantize_weight
from unsloth.kernels.nvfp4 import NVFP4QuantState, nvfp4_dequantize
from unsloth.models import float8_training as f8t
from unsloth.models.loader_utils import (
    _UnslothNVFP4Linear,
    _unsloth_compressed_tensors_nvfp4_forward,
)

GIB = 1 << 30


def _nvfp4_linear(
    out = 256,
    inp = 256,
    seed = 0,
):
    base = torch.nn.Linear(inp, out, bias = False, dtype = torch.bfloat16)
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn((out, inp), generator = g) * 0.02).to(torch.bfloat16)
    packed, scale, global_scale = fp4_quantize_weight(w, "nvfp4")
    del base._parameters["weight"]
    for key, value in (
        ("weight_packed", packed),
        ("weight_scale", scale),
        ("weight_global_scale", global_scale),
    ):
        base._parameters[key] = torch.nn.Parameter(value, requires_grad = False)
    base.__class__ = _UnslothNVFP4Linear
    base._unsloth_nvfp4_dtype = torch.bfloat16
    return base, w


class _Lora(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_layer = base
        self.lora_A = torch.nn.ModuleDict(
            {"default": torch.nn.Linear(base.in_features, 4, bias = False)}
        )
        self.lora_B = torch.nn.ModuleDict(
            {"default": torch.nn.Linear(4, base.out_features, bias = False)}
        )
        self.scaling = {"default": 2.0}


def _nvfp4_model(hidden = 4096, layers = 2):
    model = torch.nn.Sequential(*[_Lora(_nvfp4_linear(seed = i)[0]) for i in range(layers)])
    model.config = types.SimpleNamespace(hidden_size = hidden, model_type = "qwen3")
    return model


@pytest.fixture
def geforce(monkeypatch):
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8", raising = False)
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", raising = False)
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    state = {"name": "NVIDIA GeForce RTX 5090", "cap": (12, 0), "free": 64 * GIB}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *a, **k: state["name"])
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: state["cap"])
    monkeypatch.setattr(f8t, "_is_rocm_torch", lambda torch: False)
    monkeypatch.setattr(f8t, "_single_cuda_device", lambda model: torch.device("cuda", 0))
    monkeypatch.setattr(f8t, "_parallel_layout_requested", lambda: False)
    monkeypatch.setattr(f8t, "int8_lora_unavailable", lambda gpu = "current", device = None: None)
    monkeypatch.setattr(
        f8t,
        "_load_fp8_lora_kernels",
        lambda: types.SimpleNamespace(offload_supported = lambda: True),
    )
    import psutil

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: types.SimpleNamespace(available = state["free"])
    )
    return state


def test_nvfp4_base_is_flagged_for_the_first_step_like_nf4(geforce, capsys):
    model = _nvfp4_model()
    assert f8t._loaded_base_kind(model) == "quantized"
    assert f8t._nf4_base_convertible(model)
    assert f8t.int8_lora_auto_reason(model) is None
    assert f8t.int8_lora_from_env(model) == f8t.INT8_LORA_RECIPE
    assert model._unsloth_int8_lora_nf4 == f8t.INT8_LORA_NF4_PENDING
    assert "UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0" in capsys.readouterr().out


def test_nvfp4_base_opt_out_and_data_center_rules(geforce, monkeypatch):
    model = _nvfp4_model()
    monkeypatch.setenv("UNSLOTH_LORA_BASE_INT8_FROM_4BIT", "0")
    assert f8t.int8_lora_auto_reason(model) == "UNSLOTH_LORA_BASE_INT8_FROM_4BIT=0"
    monkeypatch.delenv("UNSLOTH_LORA_BASE_INT8_FROM_4BIT")
    geforce.update(name = "NVIDIA RTX PRO 6000 Blackwell Server Edition", cap = (12, 0))
    assert "only on GeForce cards" in f8t.int8_lora_auto_reason(model)


def test_mxfp4_onthefly_layer_is_not_taken_as_nvfp4():
    base, _ = _nvfp4_linear()
    assert f8t._nf4_linear(base)
    base._parameters["weight_scale"] = torch.nn.Parameter(
        base.weight_scale.to(torch.bfloat16), requires_grad = False
    )
    assert not f8t._nf4_linear(base)
    assert int8_lora.nf4_eligible_base(base) is not None


def test_nvfp4_eligibility_reads_packed_shape(monkeypatch):
    monkeypatch.setattr(int8_lora, "_device_refusal", lambda device: None)
    base, _ = _nvfp4_linear(out = 256, inp = 256)
    assert int8_lora.nf4_eligible_base(base) == "weight on cpu"
    narrow, _ = _nvfp4_linear(out = 64, inp = 256)
    weight = narrow.weight
    assert type(weight.quant_state) is NVFP4QuantState and weight.quant_state.shape == (64, 256)


def test_growth_counts_codes_minus_the_packed_weight_only():
    base, _ = _nvfp4_linear(out = 512, inp = 256)
    grow, peak = f8t._nf4_int8_growth([base])
    assert grow == 512 * 256 + 4 * 512 - 512 * 256 // 2
    assert peak >= 512 * 256


@pytest.mark.parametrize("N, K, rows", [(300, 256, 128), (1024, 384, 256), (100, 128, 4096)])
def test_row_tiles_give_the_dense_codes(N, K, rows):
    base, _ = _nvfp4_linear(out = N, inp = K, seed = N)
    weight = base.weight
    qs = weight.quant_state
    assert int8_lora.nf4_row_tiles(weight, qs, rows) == (N > rows)
    before = int8_lora.INT8_LORA_STATS["nvfp4_decode"]
    wq, ws = int8_lora.quantize_nf4_weight(weight, qs, weight.device, rows_per_chunk = rows)
    assert int8_lora.INT8_LORA_STATS["nvfp4_decode"] - before == -(-N // rows)
    dense = nvfp4_dequantize(
        base.weight_packed, base.weight_scale, base.weight_global_scale, torch.bfloat16
    )
    rq, rs = int8_lora.quantize_weight(dense)
    assert torch.equal(wq, rq) and torch.equal(ws, rs)


def test_codes_match_an_fp64_reference():
    N, K = 384, 512
    base, _ = _nvfp4_linear(out = N, inp = K, seed = 7)
    qs = base.weight.quant_state
    wq, ws = int8_lora.quantize_nf4_weight(base.weight, qs, base.weight.device, rows_per_chunk = 128)
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype = torch.float64)
    p = base.weight_packed
    codes = torch.stack((p & 15, p >> 4), -1).reshape(N, K).long()
    val = e2m1[codes & 7] * (1.0 - 2.0 * ((codes >> 3) & 1).double())
    g = base.weight_scale.double() / base.weight_global_scale.double().reshape(-1)[0]
    # Through float32 like the kernels: torch 2.16 rounds float64 to bfloat16 in one step, which differs near ties.
    w64 = (val * g.repeat_interleave(16, 1)).float().to(torch.bfloat16).double()
    h = torch.ones((1, 1), dtype = torch.float64)
    while h.shape[0] < int8_lora.GROUP:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    wr = (w64.view(N, -1, int8_lora.GROUP) @ (h / math.sqrt(int8_lora.GROUP))).view(N, K)
    amax = wr.abs().amax(1)
    ref = torch.round(wr * (127.0 / amax)[:, None])
    assert (wq.double() - ref).abs().max() <= 1
    assert (wq.double() == ref).float().mean() > 0.999
    torch.testing.assert_close(ws.double(), amax / 127.0, rtol = 1e-6, atol = 0)


def test_detached_layer_falls_back_to_the_nvfp4_forward():
    base, w = _nvfp4_linear(out = 256, inp = 256)
    assert _UnslothNVFP4Linear.forward is _unsloth_compressed_tensors_nvfp4_forward
    base.forward = lambda x: None
    base.__dict__.pop("forward")
    assert type(base).forward is _unsloth_compressed_tensors_nvfp4_forward


def test_apply_keeps_scales_and_an_offloaded_master(monkeypatch):
    base, _ = _nvfp4_linear(out = 256, inp = 256)
    state = types.SimpleNamespace(offloaded = True, dtype = torch.bfloat16, device = torch.device("cpu"))
    base.__dict__["_unsloth_fp8_lora"] = state
    restored = []
    state.restore = lambda module: restored.append(module)
    packed = base.weight_packed
    out = int8_lora._nvfp4_base_apply(base, lambda t: t.to(torch.device("cpu")))
    assert out is base and base.weight_packed is packed and not restored
    assert base.weight_scale.dtype == torch.float8_e4m3fn
    assert base.weight_global_scale.dtype == torch.float32


def test_merge_dequantize_detaches_the_int8_base():
    import types as _types

    base, _ = _nvfp4_linear(out = 256, inp = 256)
    dense = nvfp4_dequantize(
        base.weight_packed, base.weight_scale, base.weight_global_scale, torch.bfloat16
    )
    state = int8_lora.Int8NVFP4BaseState(base.weight)
    base.__dict__["_unsloth_fp8_lora"] = state
    base.forward = _types.MethodType(int8_lora._int8_nf4_base_forward, base)
    base._apply = _types.MethodType(int8_lora._nvfp4_base_apply, base)
    base.__dict__["_unsloth_fp8_lora_load_hook"] = base.register_load_state_dict_post_hook(
        int8_lora._nf4_requantize_after_load
    )
    from unsloth.models.loader_utils import _dequantize_routed_linear_

    _dequantize_routed_linear_(base)
    for key in ("_unsloth_fp8_lora", "_unsloth_fp8_lora_load_hook", "forward", "_apply"):
        assert key not in base.__dict__
    assert type(base) is torch.nn.Linear and torch.equal(base.weight.data, dense)
    x = torch.randn(3, 256, dtype = torch.bfloat16)
    torch.testing.assert_close(base(x), x @ dense.t())


def test_dequantize_without_scheme_decodes_even_with_compressed_tensors(monkeypatch):
    import sys

    calls = []

    def decompress_module(module, format = None):
        calls.append(module)
        if getattr(module, "quantization_scheme", None) is None:
            return
        module._parameters.pop("weight_packed")
        module.weight = torch.nn.Parameter(torch.zeros(module.out_features, module.in_features))

    package = types.ModuleType("compressed_tensors")
    compressors = types.ModuleType("compressed_tensors.compressors")
    compressors.decompress_module = decompress_module
    package.compressors = compressors
    monkeypatch.setitem(sys.modules, "compressed_tensors", package)
    monkeypatch.setitem(sys.modules, "compressed_tensors.compressors", compressors)

    base, _ = _nvfp4_linear(out = 128, inp = 128)
    dense = nvfp4_dequantize(
        base.weight_packed, base.weight_scale, base.weight_global_scale, torch.bfloat16
    )
    base.dequantize_()
    assert calls == [] and type(base) is torch.nn.Linear
    assert torch.equal(base.weight.data, dense)
    assert "weight_packed" not in base._parameters and "weight_scale" not in base._parameters

    scheme_base, _ = _nvfp4_linear(out = 128, inp = 128, seed = 1)
    scheme_base.quantization_scheme = object()
    scheme_base.dequantize_()
    assert calls == [scheme_base] and not scheme_base.weight.data.any()
    assert "quantization_scheme" not in scheme_base.__dict__


def _fp8_row_linear(
    out = 256,
    inp = 256,
    seed = 0,
):
    """As the loader leaves the FP8 layers of a checkpoint that mixes them with NVFP4 ones."""
    from unsloth.models import loader_utils as L

    base = torch.nn.Linear(inp, out, bias = False, dtype = torch.bfloat16)
    g = torch.Generator().manual_seed(seed)
    w = torch.randn((out, inp), generator = g) * 0.02
    scale = w.abs().amax(1, keepdim = True) / 448.0
    base.weight = torch.nn.Parameter((w / scale).to(torch.float8_e4m3fn), requires_grad = False)
    base.weight_scale = torch.nn.Parameter(scale, requires_grad = False)
    base.forward = L._unsloth_compressed_tensors_fp8_forward.__get__(base)
    base._apply = L._unsloth_compressed_tensors_fp8_apply.__get__(base)
    base._unsloth_compressed_tensors_fp8 = True
    base._unsloth_ct_compute_dtype = torch.bfloat16
    return base


def _attached(base):
    state = int8_lora.Int8FP8RowBaseState(base)
    base.__dict__["_unsloth_fp8_lora"] = state
    base.forward = types.MethodType(int8_lora._int8_nf4_base_forward, base)
    base._apply = types.MethodType(int8_lora._fp8_row_base_apply, base)
    return state


def _fp8_dense(base):
    """The weight the layer trains with today."""
    from unsloth.kernels.fp8 import weight_dequant
    return weight_dequant(base.weight, base.weight_scale, torch.bfloat16)


def test_fp8_layers_beside_nvfp4_ones_do_not_turn_int8_off(geforce, monkeypatch):
    model = _nvfp4_model()
    model.append(_Lora(_fp8_row_linear()))
    assert f8t._nf4_base_convertible(model)
    assert f8t.int8_lora_auto_reason(model) is None
    monkeypatch.setattr(int8_lora, "nf4_eligible_base", lambda module: None)
    assert len(f8t._nf4_int8_candidates(model)) == 3
    # An FP8 layer with block scales has no int8 route here: the whole model stays as it was.
    model[-1].base_layer.block_size = [128, 128]
    assert not f8t._nf4_base_convertible(model)
    assert not f8t._nf4_base_convertible(torch.nn.Sequential(_Lora(_fp8_row_linear())))


@pytest.mark.parametrize("N, K, rows", [(300, 256, 128), (100, 128, 4096)])
def test_fp8_row_tiles_give_the_dense_codes(N, K, rows):
    base = _fp8_row_linear(out = N, inp = K)
    before = int8_lora.INT8_LORA_STATS["fp8_row_decode"]
    qs = int8_lora._packed_quant_state(base)
    wq, ws = int8_lora.quantize_nf4_weight(base.weight, qs, base.weight.device, rows_per_chunk = rows)
    assert int8_lora.INT8_LORA_STATS["fp8_row_decode"] - before == -(-N // rows)
    rq, rs = int8_lora.quantize_weight(_fp8_dense(base))
    assert torch.equal(wq, rq) and torch.equal(ws, rs)


def test_fp8_row_codes_take_no_more_memory_than_the_weight():
    grow, peak = f8t._nf4_int8_growth([_fp8_row_linear(out = 512, inp = 256)])
    assert grow == 4 * 512 + (int8_lora._CACHE_T * 512 * 256) and peak >= 512 * 256


def test_detach_gives_the_fp8_layer_its_own_methods_back():
    from unsloth.kernels.fp8_lora import detach_fp8_lora_base

    base = _fp8_row_linear()
    own, x = (base.forward, base._apply), torch.randn(3, 256, dtype = torch.bfloat16)
    calls = []
    _attached(base).module_methods["forward"] = lambda x: calls.append(x)
    base(x)  # no int8 codes off the GPU: the layer's own forward runs
    assert calls and calls[0] is x
    base.__dict__["_unsloth_fp8_lora"].module_methods["forward"] = own[0]
    detach_fp8_lora_base(base)
    detach_fp8_lora_base(base)
    assert (base.forward, base._apply) == own and "_unsloth_fp8_lora" not in base.__dict__
    assert base.weight.dtype == torch.float8_e4m3fn


def test_fp8_row_apply_keeps_the_checkpoint_dtypes():
    base = _fp8_row_linear()
    scale, state = base.weight_scale.clone(), _attached(base)
    base.half()
    assert base.weight.dtype == torch.float8_e4m3fn and torch.equal(base.weight_scale, scale)
    assert state.dtype == base._unsloth_ct_compute_dtype == torch.float16
    state.offloaded, packed = True, base.weight
    state.restore = lambda module: pytest.fail("a move to where the codes are restored the master")
    base.to(torch.device("cpu"))
    assert base.weight is packed


def test_fp8_row_load_with_assign_reads_the_new_scale():
    base, other = _fp8_row_linear(seed = 0), _fp8_row_linear(seed = 1)
    other.weight_scale.data.mul_(3)
    state = _attached(base)
    base.register_load_state_dict_post_hook(int8_lora._nf4_requantize_after_load)
    base.load_state_dict(other.state_dict(), assign = True)
    assert state.quant_state.scale is base.weight_scale
    dense = int8_lora._nf4_dense(base.weight, state.quant_state, base.weight.device)
    assert torch.equal(dense, _fp8_dense(other))


def test_merge_dequantize_detaches_an_fp8_row_base():
    from unsloth.models.loader_utils import _dequantize_routed_linear_

    base = _fp8_row_linear()
    dense = _fp8_dense(base)
    _attached(base)
    _dequantize_routed_linear_(base)
    for key in ("_unsloth_fp8_lora", "forward", "_apply"):
        assert key not in base.__dict__
    assert torch.equal(base.weight.data, dense)
