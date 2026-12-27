# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Eager inference on packed GGUF weights takes the unpacking kernels, also where torch.compile cannot trace them."""

import types

import pytest
import torch

from unsloth.models import gguf_packed as gp

K, N = 64, 32


@pytest.fixture
def ops(monkeypatch):
    """gguf_ops() = the PyTorch reference (torch before 2.14), gguf_eager_ops() = the kernels. Counts who unpacked."""
    calls = []

    def make(name):
        def dequantize(
            packed,
            ggml_type,
            shape,
            dtype = torch.float32,
        ):
            calls.append(name)
            return packed.to(dtype)

        return types.SimpleNamespace(
            name = name,
            dequantize = dequantize,
            linear = lambda x, p, t, s, bias = None: torch.nn.functional.linear(
                x, dequantize(p, t, s, x.dtype), bias
            ),
            linear_backward_input = lambda g, p, t, s: g @ dequantize(p, t, s, g.dtype),
        )

    reference, kernels = make("reference"), make("kernels")
    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: kernels)
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: True)
    return calls


@pytest.mark.parametrize("order", [None, torch.arange(K - 1, -1, -1)], ids = ["as is", "permuted"])
@pytest.mark.parametrize("transposed", [False, True], ids = ["forward", "backward"])
def test_matmul_in_inference_mode(ops, order, transposed):
    weight = torch.randn(N, K)
    dense = weight if order is None else weight[:, order]
    x = torch.randn(5, N if transposed else K)
    with torch.inference_mode():
        y = gp._cached_matmul(x, weight, 12, (N, K), order, None, transposed)
    torch.testing.assert_close(y, x @ (dense if transposed else dense.t()))
    assert ops == ["kernels"]


def test_dense_weight_in_inference_mode(ops):
    weight = torch.randn(N, K)
    with torch.inference_mode():
        assert torch.equal(gp._cached_weight(weight, 12, (N, K), torch.float32, None, 5), weight)
    assert ops == ["kernels"]
