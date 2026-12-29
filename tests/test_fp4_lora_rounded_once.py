# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch
import unsloth  # noqa: F401
from unsloth.kernels import fast_lora as FL
from unsloth.kernels import utils as U

N, K, M = 256, 384, 2048


def _tensors(dense, seed = 1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, M, K, generator = g).to(torch.bfloat16)
    dy = (torch.randn(1, M, N, generator = g) * 1e-3).to(torch.bfloat16)
    A, B = torch.randn(8, K, generator = g), torch.randn(N, 8, generator = g)
    # Keeps the LoRA term under half a bf16 step of the base output.
    B *= 0.0002 * dense.float().norm() / (B @ A).norm()
    return x, dy, *(t.to(torch.bfloat16).requires_grad_(True) for t in (A, B))


def _run(W, state, A, B, x, dy):
    x = x.clone().requires_grad_(True)
    y = FL._apply(FL.LoRA_W, x, W, state, A, B, 1.0)
    return (y.detach(), *torch.autograd.grad(y, (x, A, B), dy))


def _mxfp4(monkeypatch):
    from unsloth.models import mxfp4_compressed_linear as MX

    g = torch.Generator().manual_seed(3)
    packed = torch.randint(0, 256, (N, K // 2), dtype = torch.uint8, generator = g)
    scale = torch.randint(118, 122, (N, K // 32), dtype = torch.uint8, generator = g)
    state = MX.Mxfp4PackedState(packed, scale, torch.bfloat16)
    return packed, state, state.dequantize()


def _nvfp4(monkeypatch):
    from unsloth.kernels import nvfp4 as NV

    g = torch.Generator().manual_seed(5)
    packed = torch.randint(0, 256, (N, K // 2), dtype = torch.uint8, generator = g)
    scale = torch.rand(N, K // 16, generator = g) + 0.5
    state = U.NVFP4QuantState(scale, torch.tensor([64.0]), (N, K))
    return packed, state, NV.nvfp4_dequantize(packed, state.scale, state.global_scale)


@pytest.mark.parametrize("make", [_mxfp4, _nvfp4])
def test_small_lora_keeps_its_effect(make, monkeypatch):
    W, state, dense = make(monkeypatch)
    x, dy, A, B = _tensors(dense)
    got = _run(W, state, A, B, x, dy)
    for a, b in zip(got, _run(dense, None, A, B, x, dy)):
        assert torch.equal(a, b)
    off = _run(W, state, A, torch.zeros_like(B).requires_grad_(True), x, dy)
    a, b = A.detach().float(), B.detach().float()
    for change, exact in (
        (got[0].float() - off[0].float(), (x.float() @ a.t()) @ b.t()),
        (got[1].float() - off[1].float(), (dy.float() @ b) @ a),
    ):
        kept = (change.double() * exact.double()).sum() / exact.double().square().sum()
        assert 0.9 < kept < 1.1


def test_the_old_order_can_be_asked_for(monkeypatch):
    W, state, _ = _mxfp4(monkeypatch)
    assert U._lora_fused_ok(W, state, torch.bfloat16)
    assert not U._lora_fused_ok(W, state, torch.float16)
    monkeypatch.setattr(U, "LORA_FUSED_PASSES", False)
    assert not U._lora_fused_ok(W, state, torch.bfloat16)


def test_mxfp4_without_room_for_the_16bit_weight(monkeypatch):
    from unsloth.models import mxfp4_compressed_linear as MX

    W, state, dense = _mxfp4(monkeypatch)
    x, _, A, B = _tensors(dense)

    def no_room(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("full")

    monkeypatch.setattr(MX, "dequantize_mxfp4_packed", no_room)
    chunked = lambda X, packed, scale, transpose: X @ (dense if transpose else dense.t())
    monkeypatch.setattr(MX, "mxfp4_packed_matmul", chunked)
    xa = (x[0] @ A.t()).detach()
    got = state.lora_first(x[0], W, xa, B.detach().t(), 1.0)
    want = (x[0] @ dense.t()) + (xa @ B.detach().t())
    assert torch.equal(got, want)


def test_nvfp4_compiled_forward_rounds_once(monkeypatch):
    packed, state, dense = _nvfp4(monkeypatch)
    x, _, A, B = _tensors(dense)
    want = U.matmul_lora(x, dense, None, A, B, 1.0, use_global_buffer = False)
    monkeypatch.setattr(U, "_is_compiling", lambda: True)
    with torch.no_grad():
        got = U.matmul_lora(x, packed, state, A, B, 1.0, use_global_buffer = False)
    assert torch.equal(got, want)


@pytest.mark.parametrize("route", ["function", "direct"])
def test_compiled_nvfp4_lora_keeps_its_gradients(route, monkeypatch):
    packed, state, dense = _nvfp4(monkeypatch)
    x, dy, A, B = _tensors(dense)
    A, B = torch.nn.Parameter(A.detach()), torch.nn.Parameter(B.detach())

    def forward(x, W, W_state):
        if route == "function":
            return FL._apply(FL.LoRA_W, x, W, W_state, A, B, 1.0)
        return U.matmul_lora(x, W, W_state, A, B, 1.0, use_global_buffer = False)

    x.requires_grad_(True)
    want = torch.autograd.grad(forward(x, dense, None), (x, A, B), dy)
    compiled = torch.compile(lambda x: forward(x, packed, state), backend = "aot_eager")
    got = torch.autograd.grad(compiled(x), (x, A, B), dy)
    for a, b in zip(got, want):
        assert (
            torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim = 0)
            > 0.999
        )


@pytest.mark.parametrize("rows", [64, 65])
def test_compiled_nvfp4_short_input_never_builds_the_16bit_weight(rows, monkeypatch):
    from unsloth.kernels import nvfp4 as NV

    packed, state, dense = _nvfp4(monkeypatch)
    x, _, A, B = _tensors(dense)
    x, A, B = x[0, :rows], A.detach(), B.detach()
    xa = x @ A.t()
    calls = []
    kernel = lambda X, *_: calls.append(len(X)) or X @ dense.t()
    monkeypatch.setattr(NV, "_nvfp4_matmul_fwd_packed", kernel)
    if rows == 64:
        monkeypatch.setattr(NV, "nvfp4_dequantize", None)
    got = NV.nvfp4_lora_first(x, packed, state.scale, state.global_scale, xa, B.t(), 0.5)
    assert calls == ([64] if rows == 64 else [])
    if rows == 64:
        want = torch.addmm(x @ dense.t(), xa, B.t(), alpha = 0.5)
    else:
        want = torch.addmm(torch.addmm(x[:1, :1], xa, B.t(), beta = 0, alpha = 0.5), x, dense.t())
    assert torch.equal(got, want)


def test_mxfp4_direct_gradient_does_not_keep_the_16bit_weight(monkeypatch):
    W, state, dense = _mxfp4(monkeypatch)
    x, dy, A, B = _tensors(dense)
    x.requires_grad_(True)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        y = U.matmul_lora(x, W, state, A, B, 1.0)
    assert not any(t.is_floating_point() and t.numel() == N * K for t in saved)
    got = torch.autograd.grad(y, (x, A, B), dy)
    want = torch.autograd.grad(U.matmul_lora(x, dense, None, A, B, 1.0), (x, A, B), dy)
    for a, b in zip(got, want):
        torch.testing.assert_close(a, b, rtol = 0.02, atol = 1e-4)
