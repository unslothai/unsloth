# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The out of place LoRA merge used for vLLM weight sync keeps one full-size fp32 buffer.

It reuses the fresh fp32 LoRA product for the scale and the base add, so the sync no longer
holds a scaled copy, a widened base and their sum at once. The result stays bit for bit
(weight.float() + scaling * (B @ A)).to(weight.dtype), and the base and factors are untouched.
"""

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _module(
    out_f,
    in_f,
    rank,
    n_adapters = 1,
    scale = 1.37,
    fan_in_fan_out = False,
    seed = 0,
):
    gen = torch.Generator().manual_seed(seed)
    lora_A, lora_B, scaling = {}, {}, {}
    for k in range(n_adapters):
        a = torch.nn.Linear(in_f, rank, bias = False)
        b = torch.nn.Linear(rank, out_f, bias = False)
        with torch.no_grad():
            a.weight.copy_(torch.randn(rank, in_f, generator = gen))
            b.weight.copy_(torch.randn(out_f, rank, generator = gen) * 0.1)
        lora_A[f"a{k}"], lora_B[f"a{k}"] = a, b
        scaling[f"a{k}"] = scale * (k + 1)
    return SimpleNamespace(
        active_adapters = list(lora_A),
        lora_A = lora_A,
        lora_B = lora_B,
        scaling = scaling,
        fan_in_fan_out = fan_in_fan_out,
    )


def _reference(module, weight):
    merged = None
    for name in module.active_adapters:
        delta = module.lora_B[name].weight.float() @ module.lora_A[name].weight.float()
        delta = delta * module.scaling[name]
        if module.fan_in_fan_out:
            delta = delta.T
        delta = delta.reshape(weight.shape)
        merged = delta if merged is None else merged + delta
    return (weight.float() + merged).to(weight.dtype)


class _FullSizeFp32Allocations(TorchDispatchMode):
    def __init__(self, numel):
        super().__init__()
        self.numel, self.count = numel, 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        is_inplace = func._schema.name.endswith("_") or any(
            a.alias_info and a.alias_info.is_write for a in func._schema.arguments
        )
        is_view = func._schema.returns and func._schema.returns[0].alias_info is not None
        if not is_inplace and not is_view and torch.is_tensor(out):
            if out.dtype == torch.float32 and out.numel() == self.numel:
                self.count += 1
        return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("n_adapters", [1, 2])
@pytest.mark.parametrize("fan_in_fan_out", [False, True])
@pytest.mark.parametrize("grad", [False, True])
def test_merged_weight_is_bitwise_the_fp32_sum(dtype, n_adapters, fan_in_fan_out, grad):
    from unsloth.models.rl_replacements import _unsloth_vllm_merged_weight

    module = _module(48, 40, 4, n_adapters, fan_in_fan_out = fan_in_fan_out)
    shape = (40, 48) if fan_in_fan_out else (48, 40)
    weight = torch.nn.Parameter(torch.randn(*shape).to(dtype), requires_grad = False)
    weight_before = weight.detach().clone()
    factors = [
        p.detach().clone()
        for m in (*module.lora_A.values(), *module.lora_B.values())
        for p in m.parameters()
    ]
    with torch.set_grad_enabled(grad):
        merged = _unsloth_vllm_merged_weight(module, weight)
    with torch.no_grad():
        expected = _reference(module, weight)
    assert merged.dtype == dtype and torch.equal(merged.detach(), expected)
    assert torch.equal(weight.detach(), weight_before)
    now = [
        p.detach()
        for m in (*module.lora_A.values(), *module.lora_B.values())
        for p in m.parameters()
    ]
    assert all(torch.equal(a, b) for a, b in zip(factors, now))
    if grad:
        # The in place scale and add keep the gradient of the fresh product.
        (grad_A,) = torch.autograd.grad(merged.float().sum(), [module.lora_A["a0"].weight])
        weight_ref = torch.nn.Parameter(module.lora_A["a0"].weight.detach().clone())
        delta = module.lora_B["a0"].weight.detach().float() @ weight_ref
        (grad_ref,) = torch.autograd.grad((delta * module.scaling["a0"]).sum(), [weight_ref])
        if n_adapters == 1:
            assert torch.equal(grad_A, grad_ref)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_single_adapter_merge_allocates_one_full_size_fp32_matrix(dtype):
    from unsloth.models.rl_replacements import _unsloth_vllm_merged_weight

    module = _module(64, 32, 4)
    weight = torch.nn.Parameter(torch.randn(64, 32).to(dtype), requires_grad = False)
    mode = _FullSizeFp32Allocations(weight.numel())
    with torch.no_grad(), mode:
        merged = _unsloth_vllm_merged_weight(module, weight)
    assert torch.equal(merged, _reference(module, weight))
    # The product only: no scaled copy, no widened base, no separate sum.
    assert mode.count == 1, mode.count


def test_tensor_scale_keeps_the_out_of_place_path():
    from unsloth.models.rl_replacements import _unsloth_vllm_merged_weight

    module = _module(16, 8, 2)
    module.scaling["a0"] = torch.tensor(0.75)
    weight = torch.nn.Parameter(torch.randn(16, 8).bfloat16(), requires_grad = False)
    with torch.no_grad():
        merged = _unsloth_vllm_merged_weight(module, weight)
    assert torch.equal(merged, _reference(module, weight))
