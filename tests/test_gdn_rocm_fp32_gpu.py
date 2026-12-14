# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import statistics
import time

import pytest
import torch


def _gfx11():
    if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
        return False
    arch = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", "")
    return str(arch).startswith("gfx11")


@pytest.fixture
def toy(monkeypatch):
    if not _gfx11():
        pytest.skip("needs a ROCm gfx11 GPU")
    from unsloth.models import _block_compile as block
    from unsloth.models import _gdn_op as op
    from unsloth_zoo.temporary_patches.fla_vendor import patch_vendor_fla

    patch_vendor_fla()
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    monkeypatch.setattr(op, "_FLA", None)
    monkeypatch.setattr(op, "_VARLEN", [False])
    monkeypatch.setattr(op, "_DENSE", [None])
    for name, value in (
        ("_GDN_OP", [None]),
        ("_GDN_VARLEN", [False]),
        ("_GDN_DENSE", [True]),
        ("_GDN_DENSE_INPUTS", [None]),
    ):
        if hasattr(block, name):
            monkeypatch.setattr(block, name, value)
    monkeypatch.setattr(block, "_GDN_STATS", block._GDN_STATS.copy())
    monkeypatch.setattr(block, "_route_fla_kernel", lambda: 1)
    monkeypatch.setattr(
        block, "_route_gdn_instance", lambda m: setattr(m, "_unsloth_gdn_routed", True)
    )
    monkeypatch.setattr(block, "_gdn_routed", lambda m: True)

    heads, dim = 8, 128
    width = heads * dim

    class Mixer(torch.nn.Module):
        num_v_heads = num_k_heads = heads
        head_k_dim = head_v_dim = dim

    def run(kernel, x, g, beta, cu_seqlens):
        q, k, v = x.split(width, dim = -1)
        q, k, v = (t.unflatten(-1, (heads, dim)).contiguous() for t in (q, k, v))
        y, _ = kernel(q, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True, cu_seqlens = cu_seqlens)
        return y

    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = Mixer()
            self.scan = block._gdn_chunk_adapter(chunk_gated_delta_rule)

        def forward(
            self,
            x,
            g,
            beta,
            cu_seqlens = None,
        ):
            return run(self.scan, x, g, beta, cu_seqlens)

    block._wrap(ToyDecoderLayer, {})
    layer = ToyDecoderLayer().train()
    gen = torch.Generator(device = "cuda").manual_seed(6)

    def inputs(batch, length, dtype):
        x = torch.randn(batch, length, 3 * width, device = "cuda", dtype = dtype, generator = gen)
        g = -0.1 * torch.rand(batch, length, heads, device = "cuda", generator = gen)
        beta = torch.rand(batch, length, heads, device = "cuda", dtype = dtype, generator = gen)
        return tuple(t.requires_grad_() for t in (x, g, beta))

    torch._dynamo.reset()
    cuts = torch.tensor([0, 21, 96, 256], device = "cuda", dtype = torch.int32)
    layer(*inputs(1, 256, torch.bfloat16), cu_seqlens = cuts).float().mean().backward()
    assert op.varlen_ok() and op.dense_pending(), block._GDN_STATS
    yield block, layer, inputs, lambda *a: run(chunk_gated_delta_rule, *a, None), gen
    torch._dynamo.reset()


def test_bf16_packed_warmup_then_fp32_dense_keeps_the_stock_path(toy):
    block, layer, inputs, stock, gen = toy
    compiled = torch.compile(layer, backend = "inductor", dynamic = True)
    before = block._GDN_STATS["op"]
    for length in (256, 512):
        args = inputs(2, length, torch.float32)
        ref_args = tuple(t.detach().clone().requires_grad_() for t in args)
        y = compiled(*args)
        ref = stock(*ref_args)
        dy = torch.randn(y.shape, device = y.device, dtype = y.dtype, generator = gen)
        torch.autograd.backward(y, dy)
        torch.autograd.backward(ref, dy)
        torch.cuda.synchronize()
        assert torch.isfinite(y).all()
        torch.testing.assert_close(y, ref, rtol = 1e-5, atol = 1e-5)
        for a, b in zip(args, ref_args):
            torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-5)
    assert block._GDN_STATS["op"] == before


@pytest.mark.parametrize("packed", [False, True], ids = ["dense", "packed"])
def test_fp32_after_bf16_packed_warmup_compiles_fullgraph(toy, packed):
    # zoo's float32 torch path sits behind torch.compiler.disable: it must not break a fullgraph block.
    block, layer, inputs, stock, gen = toy
    from unsloth_zoo.temporary_patches import fla_vendor

    compiled = torch.compile(layer, backend = "inductor", dynamic = True, fullgraph = True)
    before = block._GDN_STATS["op"]
    for length in (256, 512):
        batch, cuts = (
            (1, torch.tensor([0, 21, 96, length], device = "cuda", dtype = torch.int32))
            if packed
            else (2, None)
        )
        args = inputs(batch, length, torch.float32)
        ref_args = tuple(t.detach().clone().requires_grad_() for t in args)
        y = compiled(*args, cu_seqlens = cuts)
        x, g, beta = ref_args
        q, k, v = (t.unflatten(-1, (8, 128)).contiguous() for t in x.split(1024, dim = -1))
        ref = fla_vendor._rocm_fp32_chunk_gated_delta_rule(
            q, k, v, g, beta, use_qk_l2norm_in_kernel = True, cu_seqlens = cuts
        )[0]
        dy = torch.randn(y.shape, device = y.device, dtype = y.dtype, generator = gen)
        torch.autograd.backward(y, dy)
        torch.autograd.backward(ref, dy)
        torch.cuda.synchronize()
        assert torch.isfinite(y).all()
        torch.testing.assert_close(y, ref, rtol = 1e-5, atol = 1e-5)
        for a, b in zip(args, ref_args):
            torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-5)
    assert block._GDN_STATS["op"] == before


def test_bf16_dense_after_bf16_packed_warmup_uses_the_op(toy, record_property):
    block, layer, inputs, stock, gen = toy
    from unsloth.models import _utils as U

    U.patch_fla_autotuner_fast_path()
    compiled = torch.compile(layer, backend = "inductor", dynamic = True, fullgraph = True)
    before = block._GDN_STATS["op"]
    args = inputs(2, 1024, torch.bfloat16)
    ref_args = tuple(t.detach().clone().requires_grad_() for t in args)
    y = compiled(*args)
    ref = stock(*ref_args)
    dy = torch.randn(y.shape, device = y.device, dtype = y.dtype, generator = gen)
    torch.autograd.backward(y, dy)
    torch.autograd.backward(ref, dy)
    assert torch.equal(y, ref)
    assert all(torch.equal(a.grad, b.grad) for a, b in zip(args, ref_args))
    assert block._GDN_STATS["op"] > before

    medians = []
    for _ in range(3):
        times = []
        for _ in range(20):
            args = inputs(2, 1024, torch.bfloat16)
            torch.cuda.synchronize()
            start = time.perf_counter()
            compiled(*args).float().sum().backward()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        medians.append(statistics.median(times[3:]) * 1e3)
    record_property("bf16_step_ms_medians", ",".join(f"{m:.3f}" for m in medians))
    print("bf16_step_ms_medians", medians)
