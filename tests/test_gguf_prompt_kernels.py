# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import pytest
import torch

from unsloth.models import gguf_packed as gp

K, N = 64, 32


@pytest.fixture(params = [True, False], ids = ["timed", "other"])
def ops(request, monkeypatch):
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    monkeypatch.setattr(gp, "_timed_radeon", lambda device: request.param)
    monkeypatch.setattr(gp, "_zoo_unpacks_with_triton", lambda device: True)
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
    yield calls
    assert calls == ["kernels" if request.param else "reference"]


def _with_triton(monkeypatch, triton):
    kernels = pytest.importorskip("unsloth_zoo.gguf_kernels")
    monkeypatch.setattr(kernels.ops, "_HAS_TRITON", triton)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("UNSLOTH_GGUF_TRITON", raising = False)


@pytest.mark.parametrize(
    "arch, rocm, timed",
    [
        ("gfx1201", True, True),
        ("gfx1151:xnack-", True, True),
        ("gfx1200", True, True),
        ("gfx1100", True, False),
        ("", False, False),
    ],
)
def test_which_cards_were_timed(arch, rocm, timed, monkeypatch):
    monkeypatch.setattr(gp, "_ON_ROCM", rocm)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: types.SimpleNamespace(gcnArchName = arch)
    )
    assert gp._timed_radeon.__wrapped__(torch.device("cuda", 0)) is timed
    assert gp._timed_radeon.__wrapped__(torch.device("cpu")) is False


@pytest.mark.parametrize("triton,switch", [(True, None), (True, "0"), (False, None)])
def test_radeon_without_triton_keeps_the_reference(monkeypatch, triton, switch):
    # Radeon on Windows has no Triton: the zoo's own fallback needs several times the memory of the reference.
    reference, eager = types.SimpleNamespace(name = "reference"), object()
    _with_triton(monkeypatch, triton)
    if switch is not None:
        monkeypatch.setenv("UNSLOTH_GGUF_TRITON", switch)
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: eager)
    monkeypatch.setattr(gp, "_timed_radeon", lambda device: True)
    gp._zoo_unpacks_with_triton.cache_clear()
    try:
        want = eager if triton and switch is None else reference
        assert gp._inference_ops(torch.device("cuda", 0)) is want
    finally:
        gp._zoo_unpacks_with_triton.cache_clear()


@pytest.mark.parametrize("order", [None, torch.arange(K - 1, -1, -1)], ids = ["as is", "permuted"])
@pytest.mark.parametrize("transposed", [False, True], ids = ["forward", "backward"])
def test_matmul_in_inference_mode(ops, order, transposed):
    weight = torch.randn(N, K)
    dense = weight if order is None else weight[:, order]
    x = torch.randn(5, N if transposed else K)
    with torch.inference_mode():
        y = gp._cached_matmul(x, weight, 12, (N, K), order, None, transposed)
    torch.testing.assert_close(y, x @ (dense if transposed else dense.t()))


def test_dense_weight_in_inference_mode(ops):
    weight = torch.randn(N, K)
    with torch.inference_mode():
        assert torch.equal(gp._cached_weight(weight, 12, (N, K), torch.float32, None, 5), weight)


@pytest.mark.parametrize("traced", [False, True], ids = ["before torch 2.14", "torch 2.14"])
def test_nvidia_takes_the_eager_kernels_where_they_cannot_be_traced(monkeypatch, traced):
    ops = types.SimpleNamespace(name = "kernels" if traced else "reference")
    eager = types.SimpleNamespace(name = "eager")
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    monkeypatch.setattr(gp, "gguf_ops", lambda: ops)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: eager)
    monkeypatch.setattr(gp, "_nvidia_kernels_launch", lambda device: device.type == "cuda")
    assert gp._inference_ops(torch.device("cuda", 0)) is (ops if traced else eager)
    assert gp._inference_ops(torch.device("cpu")) is ops


@pytest.mark.parametrize("triton", [True, False])
def test_nvidia_without_triton_keeps_the_torch_decode(monkeypatch, triton):
    _with_triton(monkeypatch, triton)
    monkeypatch.setattr(gp, "_zoo_unpacks_with_triton", gp._zoo_unpacks_with_triton.__wrapped__)
    launch = gp._nvidia_kernels_launch.__wrapped__
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    assert launch(torch.device("cuda", 0)) is triton
    assert launch(torch.device("cpu")) is False
    monkeypatch.setattr(gp, "_ON_ROCM", True)
    assert launch(torch.device("cuda", 0)) is False


@pytest.mark.parametrize("launch", [True, False])
def test_every_layer_of_a_chain_takes_the_same_path(monkeypatch, launch):
    calls = []

    def make(name):
        def linear(
            x,
            packed,
            ggml_type,
            shape,
            bias = None,
        ):
            calls.append(name)
            return gp._reference_linear(x, packed, ggml_type, shape, bias)

        return types.SimpleNamespace(name = name, linear = linear)

    reference, eager = make("reference"), make("eager")
    monkeypatch.setattr(gp, "_ON_ROCM", False)
    monkeypatch.setattr(gp, "gguf_ops", lambda: reference)
    monkeypatch.setattr(gp, "gguf_eager_ops", lambda: eager)
    monkeypatch.setattr(gp, "_gguf_route", lambda packed: True)
    monkeypatch.setattr(gp, "_nvidia_kernels_launch", lambda device: launch)
    blocks = torch.zeros(K, K // 32 * 34, dtype = torch.uint8)
    layers = [
        gp.UnslothGGUFLinear.from_packed(blocks, 8, K, K, compute_dtype = torch.float32).eval()
        for _ in range(5)
    ]
    for rows in (1, 7):
        x = torch.randn(1, rows, K)
        with torch.inference_mode():
            for layer in layers:
                x = layer(x)
    assert calls == ["eager" if launch else "reference"] * 10
