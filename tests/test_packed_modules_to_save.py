# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import pytest
import torch
from real_accelerator import has_real_cuda
from torch import nn

import unsloth.models.loader_utils as lu
from unsloth.models import mxfp4_compressed_linear as mcl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
peft = pytest.importorskip("peft")


def _mxfp4_linear(out_f, in_f, seed):
    g = torch.Generator().manual_seed(seed)
    module = mcl.make_mxfp4_packed_linear(in_f, out_f, dtype = torch.float32)
    module.weight_packed.data.copy_(
        torch.randint(0, 256, (out_f, in_f // 2), generator = g, dtype = torch.uint8)
    )
    module.weight_scale.data.copy_(
        torch.randint(118, 124, (out_f, in_f // 32), generator = g, dtype = torch.uint8)
    )
    return module


def _nvfp4_linear(out_f, in_f, seed):
    from _nvfp4_fixtures import nvfp4_tensors
    from unsloth.models import onthefly_quant as oq

    pytest.importorskip("compressed_tensors")
    w = torch.randn(out_f, in_f, generator = torch.Generator().manual_seed(seed)) * 0.05
    packed, scale, global_scale = nvfp4_tensors(w)
    lin = nn.Linear(in_f, out_f, bias = False)
    del lin.weight
    lin.__class__ = lu._UnslothNVFP4Linear
    lin.weight_packed = nn.Parameter(packed, requires_grad = False)
    lin.weight_scale = nn.Parameter(scale, requires_grad = False)
    lin.weight_global_scale = nn.Parameter(global_scale, requires_grad = False)
    lin._unsloth_nvfp4_dtype = torch.bfloat16
    lin.dequantize_ = oq._dequantize_onthefly_.__get__(lin)
    return lin


def _int4_linear(out_f, in_f, seed):
    from test_compressed_tensors_int4 import _packed_layer
    from unsloth.models.compressed_tensors_int4 import make_int4_packed_linear
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme

    torch.manual_seed(seed)
    packed, ref, _ = _packed_layer(out_f, in_f, 4, 32, True, False, torch.bfloat16)
    scheme = QuantizationScheme(
        targets = ["Linear"],
        weights = QuantizationArgs(num_bits = 4, type = "int", symmetric = True, group_size = 32),
    )
    shapes = {k: (tuple(v.shape), v.dtype) for k, v in packed.items()}
    with torch.device("meta"):
        dense = nn.Linear(in_f, out_f, bias = False)
    module = make_int4_packed_linear(dense, scheme, shapes, torch.bfloat16, "cuda")
    for k, v in packed.items():
        if k == "weight_shape":
            module._buffers[k] = v
        else:
            module._parameters[k] = nn.Parameter(v, requires_grad = False)
    return module


def _build(kind):
    if kind == "mxfp4":
        return _mxfp4_linear(64, 64, 0), _mxfp4_linear(64, 64, 1)
    if kind == "nvfp4":
        return _nvfp4_linear(64, 64, 0), _nvfp4_linear(64, 64, 1)
    if not has_real_cuda():
        pytest.skip("the INT4 packed kernels need a CUDA device")
    pytest.importorskip("compressed_tensors")
    return _int4_linear(64, 64, 0), _int4_linear(64, 64, 1)


def _dense_weight(module):
    if isinstance(module, lu._UnslothNVFP4Linear):
        from unsloth.kernels.nvfp4 import nvfp4_dequantize
        return nvfp4_dequantize(
            module.weight_packed, module.weight_scale, module.weight_global_scale, torch.bfloat16
        )
    return module.dequantize_weight()


class _Model(nn.Module):
    def __init__(self, q, o):
        super().__init__()
        self.q = q
        self.o = o


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4", "int4"])
def test_modules_to_save_decodes_a_packed_linear(kind):
    q, o = _build(kind)
    packed_type = type(o)
    want = _dense_weight(o).clone()
    model = _Model(q, o)
    config = peft.LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q"], modules_to_save = ["o"])
    lora = peft.get_peft_model(model, config)
    wrapper = lora.base_model.model.o
    trained = wrapper.modules_to_save["default"]
    assert type(trained) is nn.Linear
    assert trained.weight.is_floating_point() and trained.weight.requires_grad
    assert torch.equal(trained.weight.detach(), want)
    assert torch.equal(wrapper.original_module.weight, want)
    assert not wrapper.original_module.weight.requires_grad
    for m in (trained, wrapper.original_module):
        assert not any(
            k.startswith("_unsloth_") and k.endswith("_packed_state") for k in m.__dict__
        )
        assert not any(n.startswith("weight_") for n in (*m._parameters, *m._buffers))
    assert isinstance(lora.base_model.model.q.base_layer, packed_type)
    x = torch.randn(3, 64, device = want.device, dtype = want.dtype)
    trained(x).float().square().mean().backward()
    assert trained.weight.grad is not None


class _Experts(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.down_proj = param

    def forward(self, x):
        return torch.einsum("ek,ekn->en", x, self.down_proj)


class _MoeModel(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.q = nn.Linear(64, 64)
        self.experts = _Experts(param)


def test_modules_to_save_decodes_a_packed_mxfp4_expert_stack():
    from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam

    g = torch.Generator().manual_seed(0)
    E, N, G = 2, 32, 2
    blocks = torch.randint(0, 256, (E, N, G, 16), generator = g, dtype = torch.uint8)
    scales = torch.randint(118, 124, (E, N, G), generator = g, dtype = torch.uint8)
    param = Mxfp4ExpertParam(blocks, mxfp4_scales = scales, mxfp4_dtype = torch.float32)
    want = param.dequantize().clone()
    model = _MoeModel(param)
    lora = peft.get_peft_model(
        model,
        peft.LoraConfig(r = 4, target_modules = ["q"], modules_to_save = ["experts"]),
    )
    trained = lora.base_model.model.experts.modules_to_save["default"]
    p = trained.down_proj
    assert type(p) is nn.Parameter and p.is_floating_point() and p.requires_grad
    assert torch.equal(p.detach(), want)
    x = torch.randn(E, want.shape[1])
    trained(x).square().mean().backward()
    assert p.grad is not None


def test_modules_to_save_on_a_dense_module_is_untouched():
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    weight = model[1].weight
    lora = peft.get_peft_model(
        model, peft.LoraConfig(r = 2, target_modules = ["0"], modules_to_save = ["1"])
    )
    assert lora.base_model.model[1].original_module.weight is weight


def test_modules_to_save_decodes_an_mxfp8_expert_stack():
    from unsloth_zoo.packed_experts import Mxfp8ExpertParam

    g = torch.Generator().manual_seed(0)
    E, N, K = 2, 64, 64
    codes = torch.randn(E, N, K, generator = g).to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.randint(120, 130, (E, N, K // 32), generator = g, dtype = torch.uint8)
    param = Mxfp8ExpertParam(codes, packed_scales = scales, packed_dtype = torch.float32)
    want = param.dequantize().clone()
    lora = peft.get_peft_model(
        _MoeModel(param),
        peft.LoraConfig(r = 4, target_modules = ["q"], modules_to_save = ["experts"]),
    )
    wrapper = lora.base_model.model.experts
    p = wrapper.modules_to_save["default"].down_proj
    assert type(p) is nn.Parameter and p.dtype == torch.float32 and p.requires_grad
    assert torch.equal(p.detach(), want)
    assert torch.equal(wrapper.original_module.down_proj, want)


class _NativeFp8Linear(nn.Linear):
    # As transformers' FineGrainedFP8 linear stores it: float8 weight, block scales, its own forward.
    def forward(self, x):
        raise AssertionError("the packed forward must not run after decoding")


def test_modules_to_save_decodes_a_native_fp8_linear():
    from unsloth.kernels.fp8 import _torch_blockwise_dequant

    g = torch.Generator().manual_seed(0)
    lin = _NativeFp8Linear(64, 64, bias = False)
    lin.weight = nn.Parameter(
        (torch.randn(64, 64, generator = g) * 4).to(torch.float8_e4m3fn), requires_grad = False
    )
    lin.weight_scale_inv = nn.Parameter(torch.rand(2, 2, generator = g) + 0.5, requires_grad = False)
    lin.block_size = (32, 32)
    want = _torch_blockwise_dequant(lin.weight, lin.weight_scale_inv, [32, 32], torch.bfloat16)
    lora = peft.get_peft_model(
        _Model(nn.Linear(64, 64), lin),
        peft.LoraConfig(r = 4, target_modules = ["q"], modules_to_save = ["o"]),
    )
    wrapper = lora.base_model.model.o
    trained = wrapper.modules_to_save["default"]
    assert type(trained) is nn.Linear and type(wrapper.original_module) is nn.Linear
    assert dict(trained.named_parameters()).keys() == {"weight"}
    assert trained.weight.dtype == torch.bfloat16 and trained.weight.requires_grad
    assert torch.equal(trained.weight.detach(), want)
    trained(torch.randn(3, 64, dtype = torch.bfloat16)).float().square().mean().backward()
    assert trained.weight.grad is not None


def test_modules_to_save_drops_a_built_mxfp4_kernel_state():
    q, o = _build("mxfp4")
    o.mxfp4_quant_state()
    assert "_unsloth_packed_state" in o.__dict__
    lora = peft.get_peft_model(
        _Model(q, o), peft.LoraConfig(r = 4, target_modules = ["q"], modules_to_save = ["o"])
    )
    wrapper = lora.base_model.model.o
    for m in (wrapper.modules_to_save["default"], wrapper.original_module):
        assert "_unsloth_packed_state" not in m.__dict__


def test_native_fp8_densify_keeps_an_accelerate_hook():
    hooks = pytest.importorskip("accelerate.hooks")
    calls = []

    class _Count(hooks.ModelHook):
        def pre_forward(self, module, *args, **kwargs):
            calls.append(1)
            return args, kwargs

    lin = _NativeFp8Linear(64, 64, bias = False)
    lin.weight = nn.Parameter(torch.randn(64, 64).to(torch.float8_e4m3fn), requires_grad = False)
    lin.weight_scale_inv = nn.Parameter(torch.ones(2, 2), requires_grad = False)
    lin.block_size = (32, 32)
    hooks.add_hook_to_module(lin, _Count())
    assert lu._densify_packed_for_modules_to_save(lin) == 1
    lin(torch.randn(2, 64, dtype = torch.bfloat16))
    assert calls == [1]
