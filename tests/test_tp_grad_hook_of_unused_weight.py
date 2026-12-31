# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A compiled layer returns None as the gradient of a weight its forward did not use (Qwen4 has such norms), and
autograd hands that None to the weight's hooks. In eager mode the hook does not run at all."""

import pytest
import torch

from unsloth.models import tp_native
from unsloth.models._block_compile import _pool_grad_hook


class _CompiledLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, used, unused):
        return x * used

    @staticmethod
    def backward(ctx, grad):
        return grad, grad, None


@pytest.mark.parametrize("kind", ["tensor parallel sum", "copy out of the graph pool"])
def test_an_unused_weight_of_a_compiled_layer_keeps_no_gradient(monkeypatch, kind):
    monkeypatch.setattr(tp_native, "_all_reduce", lambda tensor, group: tensor.contiguous() * 2)
    used, unused = (torch.nn.Parameter(torch.ones(3)) for _ in range(2))
    for p in (used, unused):
        summed = kind == "tensor parallel sum"
        p.register_hook(tp_native._sum_over_tp(None) if summed else _pool_grad_hook(p))
    x = torch.ones(3, requires_grad = True)
    _CompiledLayer.apply(x, used, unused).sum().backward()
    assert unused.grad is None
    assert used.grad.tolist() == [2.0 if kind == "tensor parallel sum" else 1.0] * 3
