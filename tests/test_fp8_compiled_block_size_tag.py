# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Non-128 block sizes must survive torch.compile: torch 2.10 drops the weight / weight_scale block_size tags."""

import pytest
import torch

from unsloth.kernels import fp8 as F8


def _layer(block, in_f, out_f):
    layer = F8.FP8Linear(in_f, out_f, block_size = block)
    layer.weight = torch.nn.Parameter(torch.ones(out_f, in_f).to(torch.float8_e4m3fn), False)
    rows = -(-out_f // block[0])
    layer.weight_scale_inv = torch.nn.Parameter(
        torch.arange(1, rows + 1, dtype = torch.float32).reshape(rows, 1), False
    )
    layer.bias = torch.nn.Parameter(torch.zeros(out_f), False)
    return layer


def test_imports_this_tree():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert Path(F8.__file__).resolve().is_relative_to(root), F8.__file__


def test_explicit_block_size_overrides_missing_tags():
    w = torch.ones(180, 100).to(torch.float8_e4m3fn)
    s = torch.tensor([[1.0], [2.0]])
    X = torch.ones(3, 100, requires_grad = True)
    y = F8.FP8BlockQuantLinear.apply(X, w, s, [96, 128])
    target = (torch.arange(180) // 96 + 1).float()
    torch.testing.assert_close(y, 100 * target.expand_as(y), rtol = 0, atol = 0)
    y.sum().backward()
    torch.testing.assert_close(X.grad, target.sum().expand_as(X), rtol = 0, atol = 0)


@pytest.mark.parametrize("rows, block", [(180, 96), (200, 64)])
@pytest.mark.parametrize("warm", [True, False])
def test_compiled_layer_keeps_a_non_128_block(rows, block, warm):
    torch._dynamo.reset()
    layer = _layer((block, 128), 100, rows)
    target = (torch.arange(rows) // block + 1).float()
    if warm:
        layer(torch.ones(3, 100, requires_grad = True))
    compiled = torch.compile(lambda x: layer(x), fullgraph = True, backend = "eager", dynamic = True)
    try:
        for m in (3, 5):
            x = torch.ones(m, 100, requires_grad = True)
            torch._dynamo.mark_dynamic(x, 0)
            y = compiled(x)
            y.sum().backward()
            torch.testing.assert_close(y, 100 * target.expand_as(y), rtol = 0, atol = 0)
            torch.testing.assert_close(x.grad, target.sum().expand_as(x), rtol = 0, atol = 0)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("rows, block", [(180, 96), (200, 64)])
def test_fbgemm_block_linear_keeps_a_non_128_block(rows, block):
    torch._dynamo.reset()
    w = torch.ones(rows, 100).to(torch.float8_e4m3fn)
    r = -(-rows // block)
    s = torch.arange(1, r + 1, dtype = torch.float32).reshape(r, 1)
    w.block_size = s.block_size = [block, 128]
    target = (torch.arange(rows) // block + 1).float()
    try:
        x = torch.ones(3, 100, requires_grad = True)
        y = F8.fp8_fbgemm_block_linear(x, w, s)
        y.sum().backward()
        torch.testing.assert_close(y, 100 * target.expand_as(y), rtol = 0, atol = 0)
        torch.testing.assert_close(x.grad, target.sum().expand_as(x), rtol = 0, atol = 0)
    finally:
        torch._dynamo.reset()


def test_non_power_of_two_block_takes_the_dequant_route(monkeypatch):
    # A 96-row block does not compile in the Triton block GEMM: route it to dequant + matmul even where the
    # fp8 kernels are otherwise usable.
    monkeypatch.setattr(F8, "_fp8_kernel_unsupported", lambda *a, **k: False)
    monkeypatch.setattr(F8, "_fp8_device_lacks_mma", lambda *a, **k: False)

    def _no_gemm(*a, **k):
        raise AssertionError("block GEMM called for a non power of two block")

    monkeypatch.setattr(F8, "fp8_block_matmul", _no_gemm)
    monkeypatch.setattr(F8, "act_quant", _no_gemm)
    w = torch.ones(180, 128).to(torch.float8_e4m3fn)
    s = torch.tensor([[1.0], [2.0]])
    X = torch.ones(3, 128, requires_grad = True)
    y = F8.FP8BlockQuantLinear.apply(X, w, s, [96, 128])
    target = (torch.arange(180) // 96 + 1).float()
    torch.testing.assert_close(y, 128 * target.expand_as(y), rtol = 0, atol = 0)
    y.sum().backward()
    torch.testing.assert_close(X.grad, target.sum().expand_as(X), rtol = 0, atol = 0)
