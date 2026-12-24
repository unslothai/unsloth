# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""fp16 GEMMs with an fp32 output under allow_fp16_accumulation (CPU: cuBLAS's refusal is emulated)."""

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_speed as S  # noqa: E402
from core.inference import diffusion_vae_fused as F  # noqa: E402

matmul = torch.backends.cuda.matmul
pytestmark = pytest.mark.skipif(
    not hasattr(matmul, "allow_fp16_accumulation"),
    reason = "torch < 2.7 has no allow_fp16_accumulation",
)

_REFUSAL = "gemm input type at::Half and output type float is not supported with allowFP16AccumulationCuBLAS"


@pytest.fixture
def fp16_accum_on():
    before = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = True
    yield
    matmul.allow_fp16_accumulation = before


def _cublas_like(real):
    """``real`` that refuses half inputs with a float32 output while the flag is on, as CUDABlas.cpp does."""
    seen = []

    def gemm(
        a,
        b,
        *args,
        out_dtype = None,
        **kwargs,
    ):
        seen.append((a.dtype, out_dtype, bool(matmul.allow_fp16_accumulation)))
        if out_dtype is None:
            return real(a, b, *args, **kwargs)
        if (
            a.dtype == torch.float16
            and out_dtype == torch.float32
            and matmul.allow_fp16_accumulation
        ):
            raise RuntimeError(_REFUSAL)
        return real(a.float(), b.float()).to(out_dtype)

    return gemm, seen


def _softmax_kernels():
    class Launch:
        def __getitem__(self, grid):
            def run(scores, probs, s_len, s_pad, scale, **_):
                p = torch.softmax(scores[..., :s_len] * scale, dim = -1)
                probs.zero_()
                probs[..., :s_len] = p.to(probs.dtype)

            return run

    return types.SimpleNamespace(softmax_rows = Launch())


def _qkv(
    dtype,
    length = 70,
    d = 384,
):
    g = torch.Generator().manual_seed(0)
    return [torch.randn(2, length, d, generator = g).to(dtype) for _ in range(3)]


def _reference(q, k, v):
    s = q.float() @ k.float().transpose(1, 2) * q.shape[-1] ** -0.5
    return (torch.softmax(s, -1).to(v.dtype).float() @ v.float()).to(v.dtype)


@pytest.fixture
def fake_attention(monkeypatch):
    gemm, seen = _cublas_like(torch.bmm)
    monkeypatch.setattr(F, "_kernels", _softmax_kernels)
    monkeypatch.setattr(torch, "bmm", gemm)
    return seen


def test_vae_attention_fp16_runs_under_fp16_accumulation_and_restores_it(
    fake_attention, fp16_accum_on
):
    q, k, v = _qkv(torch.float16)
    out = F.single_head_attention(q, k, v)
    assert torch.allclose(out.float(), _reference(q, k, v).float(), atol = 2e-3, rtol = 2e-3)
    # both GEMMs ran with the flag off (fp32 accumulation, as on a card where it is never set)
    assert fake_attention and all(not on for _, _, on in fake_attention)
    assert matmul.allow_fp16_accumulation is True


def test_vae_attention_restores_the_flag_when_the_body_raises(monkeypatch, fp16_accum_on):
    def boom(*a, **k):
        raise RuntimeError("kernel exploded")

    monkeypatch.setattr(F, "_kernels", _softmax_kernels)
    monkeypatch.setattr(torch, "bmm", boom)
    q, k, v = _qkv(torch.float16)
    with pytest.raises(RuntimeError, match = "exploded"):
        F.single_head_attention(q, k, v)
    assert matmul.allow_fp16_accumulation is True
    assert not S._fp16_accum_scopes


def _entered(monkeypatch):
    entered = []
    monkeypatch.setattr(
        S, "fp16_accumulation_scope", lambda v: entered.append(v) or S.nullcontext()
    )
    return entered


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_scope_is_a_noop_for_non_fp16(monkeypatch, dtype, fp16_accum_on):
    entered = _entered(monkeypatch)
    with S.fp32_out_gemm_scope(dtype):
        pass
    assert entered == []


def test_scope_is_a_noop_while_this_thread_compiles(monkeypatch, fp16_accum_on):
    from core.inference import diffusion_compiling as C

    entered = _entered(monkeypatch)
    monkeypatch.setattr(C, "is_compiling", lambda: True)
    with S.fp32_out_gemm_scope(torch.float16):
        pass
    assert entered == []


def test_scope_is_entered_while_another_thread_compiles(monkeypatch, fp16_accum_on):
    # torch 2.13 to 2.15 report a background compile on every thread; the render thread still needs the scope
    from core.inference import diffusion_compiling as C

    entered = _entered(monkeypatch)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(C, "_OPEN", [1])
    monkeypatch.setitem(C._STATE, "per_thread", False)  # torch before 2.16
    with S.fp32_out_gemm_scope(torch.float16):
        pass
    assert entered == [False]


def test_scope_is_entered_even_when_the_flag_reads_off(monkeypatch):
    # another thread's scope may hold it off now and restore it mid-body; only an own token keeps it off
    entered = _entered(monkeypatch)
    before = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = False
    try:
        with S.fp32_out_gemm_scope(torch.float16):
            pass
    finally:
        matmul.allow_fp16_accumulation = before
    assert entered == [False]


def test_overlapping_scope_closing_first_keeps_the_flag_off(fp16_accum_on):
    outer = S.fp16_accumulation_scope(False)
    outer.__enter__()
    inner = S.fp32_out_gemm_scope(torch.float16)
    inner.__enter__()
    outer.__exit__(None, None, None)  # the other owner closes first
    assert matmul.allow_fp16_accumulation is False
    inner.__exit__(None, None, None)
    assert matmul.allow_fp16_accumulation is True
    assert not S._fp16_accum_scopes


def test_scope_writes_during_it_go_to_the_restored_value(fp16_accum_on):
    with S.fp32_out_gemm_scope(torch.float16):
        assert matmul.allow_fp16_accumulation is False
        S._write_fp16_accum(matmul, False)  # a render turning it off meanwhile is kept
    assert matmul.allow_fp16_accumulation is False
