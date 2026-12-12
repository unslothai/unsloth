# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""ROCm gfx11, a float32 model: the first GDN call (and its self-check) is float32.

fla's float32 kernels fault on gfx11, so the self-check must check the bfloat16 kernels the fast op
runs; a float32 check fails and used to leave the float32 opaque op off, so fullgraph broke."""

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
def toy_fp32_first(monkeypatch):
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
    # A float32 model: the first call (eager setup, then the self-check) sees float32.
    layer(*inputs(2, 256, torch.float32)).mean().backward()
    yield block, layer, inputs, lambda *a: run(chunk_gated_delta_rule, *a, None), gen
    torch._dynamo.reset()


def test_fp32_first_step_time(toy_fp32_first, record_property):
    # Timing only, no routing assertion: runs on every revision for a like-for-like step time.
    block, layer, inputs, stock, gen = toy_fp32_first
    compiled = torch.compile(layer, backend = "inductor", dynamic = True)
    for _ in range(3):
        compiled(*inputs(2, 1024, torch.float32)).sum().backward()
    medians = []
    for _ in range(3):
        times = []
        for _ in range(20):
            args = inputs(2, 1024, torch.float32)
            torch.cuda.synchronize()
            start = time.perf_counter()
            compiled(*args).sum().backward()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        medians.append(statistics.median(times[3:]) * 1e3)
    record_property("fp32_first_step_ms_medians", ",".join(f"{m:.3f}" for m in medians))
    record_property("gdn_stats", repr(dict(block._GDN_STATS)))
    print("fp32_first_step_ms_medians", medians, dict(block._GDN_STATS))


def test_fp32_first_load_compiles_fullgraph(toy_fp32_first):
    block, layer, inputs, stock, gen = toy_fp32_first
    from unsloth_zoo.temporary_patches import fla_vendor

    assert block._GDN_STATS["self_check"] is True and block._GDN_OP[0], block._GDN_STATS
    compiled = torch.compile(layer, backend = "inductor", dynamic = True, fullgraph = True)
    fp32_before = block._GDN_STATS["fp32_torch"]
    for length, packed in ((256, False), (512, False), (256, True), (512, True)):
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
        torch.testing.assert_close(y, ref, rtol = 1e-5, atol = 1e-5)
        for a, b in zip(args, ref_args):
            torch.testing.assert_close(a.grad, b.grad, rtol = 1e-5, atol = 1e-5)
    assert block._GDN_STATS["fp32_torch"] > fp32_before
    # bfloat16 later in the same process still takes the fast op.
    op_before = block._GDN_STATS["op"]
    args = inputs(2, 256, torch.bfloat16)
    ref_args = tuple(t.detach().clone().requires_grad_() for t in args)
    y = compiled(*args)
    ref = stock(*ref_args)
    assert torch.equal(y, ref)
    assert block._GDN_STATS["op"] > op_before
