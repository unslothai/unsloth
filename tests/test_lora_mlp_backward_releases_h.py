# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""LoRA_MLP.backward frees the reconstructed activation h before the gate / up gradients allocate.

The GLU backward returns h in DW's buffer. Holding either name kept a tokens x intermediate tensor alive
through the gate / up LoRA gradients and the input gradient. The test records a weak reference to the
tensor the GLU backward returns and checks it is dead once the gate / up gradients start, with and
without the down-projection dropout replay. Gradients must match a plain PyTorch reference.
"""

from __future__ import annotations

import types
import weakref

import pytest
import torch
import unsloth  # noqa: F401

from unsloth.kernels import fast_lora
from unsloth.kernels.swiglu import _DWf_DW_dfg_traced

H, I, T = 32, 48, 6


def _swiglu_fg_reference(e, g):
    return torch.nn.functional.silu(e.float()).to(e.dtype) * g


def _mlp(lora_dropout):
    from peft import LoraConfig, get_peft_model

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(H, I, bias = False)
            self.up_proj = torch.nn.Linear(H, I, bias = False)
            self.down_proj = torch.nn.Linear(I, H, bias = False)

        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    torch.manual_seed(3407)
    cfg = LoraConfig(
        r = 4,
        lora_alpha = 8,
        lora_dropout = lora_dropout,
        target_modules = ["gate_proj", "up_proj", "down_proj"],
        init_lora_weights = False,
    )
    model = get_peft_model(MLP().float(), cfg)
    model.train()
    return model


@pytest.mark.parametrize("lora_dropout", [0.0, 0.25])
def test_h_released_before_gate_up_grads(monkeypatch, lora_dropout):
    refs = []
    alive_at_gate_up = []

    def glu_backward(DW, e, g):
        out = _DWf_DW_dfg_traced(DW, e, g)
        refs.append(weakref.ref(out[0]))
        return out

    def checked(fn):
        def wrapper(*args, **kwargs):
            alive_at_gate_up.append(any(r() is not None for r in refs))
            return fn(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(fast_lora, "swiglu_fg_kernel", _swiglu_fg_reference)
    monkeypatch.setattr(fast_lora, "swiglu_DWf_DW_dfg_kernel", glu_backward)
    # Shared-X path and the separate gate / up path.
    monkeypatch.setattr(
        fast_lora, "_shared_lora_backward", checked(fast_lora._shared_lora_backward)
    )
    monkeypatch.setattr(fast_lora, "_lora_AB_grads", checked(fast_lora._lora_AB_grads))

    model = _mlp(lora_dropout)
    mlp = model.base_model.model
    x = torch.randn(1, T, H, requires_grad = True)

    # PEFT reference, same dropout masks.
    torch.manual_seed(0)
    model(x).square().sum().backward()
    ref_dx = x.grad.clone()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none = True)
    x.grad = None

    mlp.forward = types.MethodType(fast_lora.apply_lora_mlp_swiglu, mlp)
    torch.manual_seed(0)
    mlp(x).square().sum().backward()

    assert refs, "the fused LoRA MLP backward did not run"
    assert alive_at_gate_up and not any(
        alive_at_gate_up
    ), "h still alive at the gate / up gradients"
    torch.testing.assert_close(x.grad, ref_dx, rtol = 1e-4, atol = 1e-5)
    for n, p in model.named_parameters():
        if p.requires_grad:
            torch.testing.assert_close(p.grad, ref_grads[n], rtol = 1e-4, atol = 1e-5, msg = n)
