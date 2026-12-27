# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A LoRA on NemoChonk's packed experts is added before their product is rounded to 16 bit, so a small one is not lost."""

import inspect
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from real_accelerator import has_real_cuda

peft = pytest.importorskip("peft")
MU = pytest.importorskip("unsloth_zoo.temporary_patches.moe_utils")
if not hasattr(MU, "_lora_joins_packed_base"):
    pytest.skip("this unsloth_zoo adds the LoRA after the product", allow_module_level = True)

from unsloth.models.nemochonk.modeling import NemoChonkExperts
from unsloth_zoo import packed_experts as PE
from unsloth_zoo.temporary_patches.moe_fp8_grouped import fp8_block_grouped_mm

BF16 = torch.bfloat16
E, H, I, TOKENS, TOP_K, R = 4, 256, 512, 1024, 2, 8
CONFIG = SimpleNamespace(
    n_routed_experts = E,
    moe_latent_size = H,
    moe_intermediate_size = I,
    relu_clamp_scale = 16.0,
    hidden_act = "relu2",
    unsloth_experts_format = None,
    unsloth_dense_expert_stacks = None,
)
FORMATS = {
    "mxfp4": PE.quantize_experts_mxfp4,
    "nvfp4": PE.quantize_experts_nvfp4,
    "mxfp8": PE.quantize_experts_mxfp8,
    "fp8_block": PE.quantize_experts_fp8_block,
}


@pytest.fixture(autouse = True)
def _peft_reads_packed_stacks():
    from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4
    MU.patch_param_wrapper_for_moe()
    patch_peft_param_wrapper_mxfp4()


def _experts(kind):
    """(packed stacks, the same weights in fp32)"""
    packed = NemoChonkExperts(CONFIG, 0)
    g = torch.Generator().manual_seed(0)
    exact = {}
    for name, shape in (("gate_up_proj", (E, I, H)), ("down_proj", (E, H, I))):
        param = FORMATS[kind](
            (torch.randn(shape, generator = g) * 0.08).to(BF16), BF16, transposed = False
        )
        exact[name] = param.dequantize(torch.float32) if kind != "mxfp4" else _mxfp4_values(param)
        packed._parameters[name] = param
    return packed, exact


def _mxfp4_values(param):
    from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
    return mxfp4_dequantize_torch(
        param.data, param.mxfp4_scales, dtype = torch.float32, transpose = False
    )


def _with_lora(experts, exact, name, size):
    holder = nn.Module()
    holder.experts = experts
    config = peft.LoraConfig(
        r = R, lora_alpha = R, target_modules = [], target_parameters = [f"experts.{name}"]
    )
    model = peft.get_peft_model(holder, config, autocast_adapter_dtype = False)
    wrapper = model.base_model.model.experts
    a, b = wrapper.lora_A["default"].weight, wrapper.lora_B["default"].weight
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        a.copy_(torch.randn(a.shape, generator = g) * a.shape[-1] ** -0.5)
        b.copy_(torch.randn(b.shape, generator = g))
        b.mul_(size * exact[name].norm() / wrapper.get_delta_weight("default").float().norm())
    return model.to(BF16).train()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks = [
                pytest.mark.gpu,
                pytest.mark.skipif(not has_real_cuda(), reason = "needs an NVIDIA card"),
            ],
        ),
    ],
)
@pytest.mark.parametrize("size", [2e-4, 1e-4])
@pytest.mark.parametrize("kind", list(FORMATS))
def test_a_small_lora_reaches_the_output_and_its_gradient(kind, size, device):
    if kind == "fp8_block" and "addend" not in inspect.signature(fp8_block_grouped_mm).parameters:
        pytest.skip("this unsloth_zoo adds the LoRA after the product of FP8 blocks")
    experts, exact = _experts(kind)
    model = _with_lora(experts, exact, "down_proj", size)
    wrapper = model.base_model.model.experts
    g = torch.Generator().manual_seed(2)
    x = torch.randn(TOKENS, H, generator = g).to(BF16)
    index = torch.arange(TOKENS * TOP_K).remainder(E).view(TOKENS, TOP_K)
    weights = torch.full((TOKENS, TOP_K), 0.5, dtype = BF16)
    dy = torch.randn(TOKENS, H, generator = g).to(BF16)

    def run(module, x, weights, dy):
        module, x, weights, dy = (
            module.to(device),
            x.detach().to(device).requires_grad_(True),
            weights.to(device),
            dy.to(device),
        )
        a, b = module.lora_A["default"].weight, module.lora_B["default"].weight
        y = module(x, index.to(device), weights)
        grads = torch.autograd.grad(y, [x, a, b], dy)
        with torch.no_grad():
            whole = b.clone()
            b.zero_()
            off = module(x, index.to(device), weights)
            b.copy_(whole)
        return y.detach().float(), off.float(), grads

    y, off, grads = run(wrapper, x, weights, dy)
    # The same adapter on the same weights, unpacked and in fp32.
    reference = _with_lora(_dense(exact), exact, "down_proj", size).float().base_model.model.experts
    with torch.no_grad():
        for part in ("lora_A", "lora_B"):
            getattr(reference, part)["default"].weight.copy_(
                getattr(wrapper, part)["default"].weight
            )
    want, want_off, want_grads = run(reference, x.float(), weights.float(), dy.float())
    term = want - want_off
    kept = ((y - off) * term).sum() / term.square().sum()
    assert 0.8 < kept < 1.2, f"{kind} {size}: only {float(kept):.3f} of the LoRA reaches the output"
    for ours, ref in zip(grads, want_grads):
        assert (ours.float() - ref).norm() < 0.03 * ref.norm()


def _dense(exact):
    dense = NemoChonkExperts(CONFIG, 0)
    for name, value in exact.items():
        dense._parameters[name] = nn.Parameter(value.clone(), requires_grad = False)
    return dense


@pytest.mark.parametrize("kind", ["mxfp4", "nvfp4"])
def test_the_switch_brings_the_old_order_back(kind, monkeypatch):
    experts, exact = _experts(kind)
    wrapper = _with_lora(experts, exact, "down_proj", 2e-4).base_model.model.experts
    x = torch.randn(TOKENS, H, generator = torch.Generator().manual_seed(2)).to(BF16)
    index = torch.arange(TOKENS * TOP_K).remainder(E).view(TOKENS, TOP_K)
    weights = torch.full((TOKENS, TOP_K), 0.5, dtype = BF16)
    with torch.no_grad():
        new = wrapper(x, index, weights)
        monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
        old = wrapper(x, index, weights)
    assert not torch.equal(new, old)


def test_unpacked_experts_keep_their_lora():
    _, exact = _experts("nvfp4")
    wrapper = _with_lora(_dense(exact), exact, "down_proj", 0.1).float().base_model.model.experts
    x = torch.randn(TOKENS, H, generator = torch.Generator().manual_seed(2))
    index = torch.arange(TOKENS * TOP_K).remainder(E).view(TOKENS, TOP_K)
    weights = torch.full((TOKENS, TOP_K), 0.5)
    with torch.no_grad():
        on = wrapper(x, index, weights)
        wrapper.lora_B["default"].weight.zero_()
        assert (on - wrapper(x, index, weights)).norm() > 0.05 * on.norm()


@pytest.mark.skipif(not hasattr(MU, "_lora_by_routed_rows"), reason = "older unsloth_zoo")
@pytest.mark.parametrize("kind", list(FORMATS))
def test_a_written_token_reads_the_lora_of_the_experts_in_use_only(kind, monkeypatch):
    many = SimpleNamespace(**{**vars(CONFIG), "n_routed_experts": 32})
    monkeypatch.setattr(sys.modules[__name__], "CONFIG", many)
    monkeypatch.setattr(sys.modules[__name__], "E", many.n_routed_experts)
    experts, exact = _experts(kind)
    wrapper = _with_lora(experts, exact, "down_proj", 0.1).base_model.model.experts
    x = torch.randn(2, H, generator = torch.Generator().manual_seed(2)).to(BF16)
    index = torch.tensor([[7, 30], [2, 7]])
    weights = torch.full((2, TOP_K), 0.5, dtype = BF16)
    seen, take = [], MU.take_moe_lora_stash

    def spy(module, name):
        lora = take(module, name)
        if hasattr(lora, "add_rows"):
            seen.append(lora)
        return lora

    monkeypatch.setattr(MU, "take_moe_lora_stash", spy)
    with torch.no_grad():
        by_rows = wrapper(x, index, weights)
        assert seen[-1].whole is None
        monkeypatch.setattr(MU, "_lora_by_routed_rows", lambda *args: False)
        whole = wrapper(x, index, weights)
        assert seen[-1].whole is not None
        wrapper.lora_B["default"].weight.zero_()
        assert (whole - wrapper(x, index, weights)).norm() > 0.05 * whole.norm()
    assert (by_rows - whole).norm() < 0.01 * whole.norm()


@pytest.mark.skipif(not hasattr(MU, "_lora_by_routed_rows"), reason = "older unsloth_zoo")
def test_every_layer_reads_by_rows_when_writing_and_never_in_a_checkpoint(monkeypatch):
    from unsloth_zoo.gradient_checkpointing import Unsloth_Gradient_Checkpointer

    many = SimpleNamespace(**{**vars(CONFIG), "n_routed_experts": 32})
    monkeypatch.setattr(sys.modules[__name__], "CONFIG", many)
    monkeypatch.setattr(sys.modules[__name__], "E", many.n_routed_experts)
    chain = nn.Module()
    chain.layers = nn.ModuleList(nn.Module() for _ in range(3))
    for layer in chain.layers:
        layer.experts = _experts("mxfp4")[0]
    names = ["experts.gate_up_proj", "experts.down_proj"]
    config = peft.LoraConfig(r = R, target_modules = [], target_parameters = names)
    model = peft.get_peft_model(chain, config, autocast_adapter_dtype = False).to(BF16)
    x = torch.randn(2, H, generator = torch.Generator().manual_seed(2)).to(BF16)
    index = torch.tensor([[7, 30], [2, 7]])
    weights = torch.full((2, TOP_K), 0.5, dtype = BF16)
    answers, ask = [], MU._lora_by_routed_rows
    monkeypatch.setattr(
        MU, "_lora_by_routed_rows", lambda *args: answers.append(ask(*args)) or answers[-1]
    )

    fixed, combine = [], MU.combine_permuted_moe_outputs
    monkeypatch.setattr(
        MU, "combine_permuted_moe_outputs", lambda *args: fixed.append(1) or combine(*args)
    )

    def write():
        answers.clear()
        fixed.clear()
        with torch.no_grad():
            h = x
            for layer in model.base_model.model.layers:
                h = layer.experts(h, index, weights)
        return list(answers)

    write()  # PEFT's wrapper runs the first call twice
    assert (
        write() == [True] * 6 and len(fixed) == 3
    )  # writing adds up in a fixed order, training does not
    answers.clear()
    fixed.clear()
    h = x.clone().requires_grad_(True)
    for layer in model.base_model.model.layers:
        run = lambda h, experts = layer.experts: experts(h, index, weights)
        h = Unsloth_Gradient_Checkpointer.apply(run, h)
    assert answers == [False] * 6
    h.sum().backward()
    assert answers == [False] * 12 and not fixed
    assert write() == [True] * 6
