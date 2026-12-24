# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm k/v heads-major copy (diffusion_attention._heads_major): the Triton copy equals ``permute().contiguous()``
byte for byte (Triton interpreter on CPU), and every case it does not take keeps the stock copy."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

torch = pytest.importorskip("torch")
triton = pytest.importorskip("triton")

from core.inference import diffusion_attention as A  # noqa: E402


@pytest.fixture
def interp(monkeypatch):
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.delenv(A.ROCM_HEADS_MAJOR_COPY_ENV, raising = False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(A, "_HM_FAILED", [False])
    A._heads_major_kernel.cache_clear()
    for name in ("tl",):
        A.__dict__.pop(name, None)
    yield
    getattr(A._heads_major_kernel, "cache_clear", lambda: None)()


def _bshd(
    seq,
    heads = 3,
    dim = 128,
    dtype = torch.bfloat16,
    fused = 1,
):
    g = torch.Generator().manual_seed(seq)
    # a q / k / v slice of a fused projection: token stride fused * heads * dim
    full = torch.randn(2, seq, fused * heads * dim, generator = g).to(dtype)
    return full[..., : heads * dim].unflatten(-1, (heads, dim))


@pytest.mark.parametrize("seq", [2, 63, 64, 130])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("fused", [1, 3])
@pytest.mark.parametrize("dim", [64, 128])
def test_the_triton_copy_is_byte_identical(interp, seq, dtype, fused, dim):
    t = _bshd(seq, dim = dim, dtype = dtype, fused = fused)
    before = A.HM_STATS["fast"]
    got = A._heads_major(t)
    assert A.HM_STATS["fast"] == before + 1 and not A._HM_FAILED[0]  # the Triton copy itself ran
    ref = t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
    assert got.stride() == ref.stride()
    bits = torch.int16 if dtype != torch.float32 else torch.int32
    assert torch.equal(got.contiguous().view(bits), ref.contiguous().view(bits))


def test_a_slice_with_a_storage_offset_is_byte_identical(interp):
    full = _bshd(70, fused = 1).flatten(2)
    full = torch.cat([full, full * 2, full * 3], dim = -1)  # [2, 70, 3 * H * D], fused qkv
    v = full[..., 2 * 384 :].unflatten(-1, (3, 128))
    assert v.storage_offset() > 0
    got = A._heads_major(v)
    assert torch.equal(got, v.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3))


def test_an_oom_propagates_and_does_not_disable(interp, monkeypatch):
    real_empty = torch.empty

    def oom(*a, **k):
        raise torch.OutOfMemoryError("full")

    monkeypatch.setattr(torch, "empty", oom)
    with pytest.raises(torch.OutOfMemoryError):
        A._fast_heads_major(_bshd(8))
    monkeypatch.setattr(torch, "empty", real_empty)
    assert not A._HM_FAILED[0]


def test_subclasses_and_negated_views_keep_the_stock_copy(interp):
    t = _bshd(8, dtype = torch.float32)
    assert A._fast_heads_major(torch._neg_view(t)) is None

    class Sub(torch.Tensor):
        pass

    assert A._fast_heads_major(t.as_subclass(Sub)) is None


def test_cases_it_does_not_take_keep_the_stock_copy(interp, monkeypatch):
    t = _bshd(8, dim = 96)
    assert A._fast_heads_major(t) is None  # head dim not a power of two it handles
    t = _bshd(8).requires_grad_(True)
    assert A._fast_heads_major(t) is None  # autograd: no backward in the kernel
    monkeypatch.setenv(A.ROCM_HEADS_MAJOR_COPY_ENV, "0")
    assert A._fast_heads_major(_bshd(8)) is None


def test_a_launch_failure_falls_back_for_good(interp, monkeypatch):
    def broken():
        raise RuntimeError("no HIP")

    monkeypatch.setattr(A, "_heads_major_kernel", broken)
    t = _bshd(8)
    ref = t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)
    assert torch.equal(A._heads_major(t), ref)
    assert A._HM_FAILED[0]


def test_forward_ad_vmap_and_zero_tensors_keep_the_stock_copy(interp):
    import torch.autograd.forward_ad as fwAD

    t = _bshd(8, dtype = torch.float32)
    with fwAD.dual_level():
        d = fwAD.make_dual(t, torch.ones_like(t))
        assert A._fast_heads_major(d) is None
        got = A._heads_major(d)
        assert fwAD.unpack_dual(got)[1] is not None  # the tangent survives the stock copy
    seen = []
    torch.func.vmap(lambda x: seen.append(A._fast_heads_major(x)) or x)(torch.stack([t, t]))
    assert seen == [None] and not A._HM_FAILED[0]
    assert A._fast_heads_major(torch._efficientzerotensor(t.shape, dtype = t.dtype)) is None


def test_a_launch_failure_clears_the_pending_device_error(interp, monkeypatch):
    from core.inference import host_pinning

    cleared = []
    monkeypatch.setattr(host_pinning, "consume_cuda_error", lambda: cleared.append(1))

    def broken():
        raise RuntimeError("Triton Error [HIP]")

    monkeypatch.setattr(A, "_heads_major_kernel", broken)
    assert A._fast_heads_major(_bshd(8)) is None and cleared == [1]
