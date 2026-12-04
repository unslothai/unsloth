# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The compiled fp8 GEMM on cards without row-wise _scaled_mm is an opaque custom op: the kernel launches at run time
with Triton's own specialization (as in eager), and a launch that cannot run takes the tensorwise GEMM inside it."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

pytest.importorskip("torchao")
from torchao.quantization.quantize_.workflows.float8 import float8_tensor as f8t  # noqa: E402

from core.inference import diffusion_compile_config as compile_config  # noqa: E402
from core.inference import diffusion_fp8_triton_gemm as tg  # noqa: E402
from core.inference import diffusion_fp8_unit_scale as us  # noqa: E402
from core.inference import diffusion_transformer_quant as tq  # noqa: E402

SCHEMA = (
    "unsloth_studio::fp8_rowwise_gemm_rt(Tensor a, Tensor a_scale, Tensor w, Tensor b_scale, Tensor? bias, "
    "ScalarType output_dtype, bool fast_accum, bool acc_fp32) -> Tensor"
)


def _sibling(name: str):
    spec = importlib.util.spec_from_file_location(
        f"_fp8_opaque_{name}", Path(__file__).with_name(f"{name}.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rf = _sibling("test_diffusion_fp8_rowwise_fallback")


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    us.uninstall()
    compile_config._reset_for_tests()
    for name in (us.UNIT_SCALE_ENV, us.MIN_ROWS_ENV, tg.ENV):
        monkeypatch.delenv(name, raising = False)
    us._ROWWISE.clear()
    us._FP32_OUT.clear()
    for name, stub in (
        ("_persisted_rowwise", lambda index: None),
        ("_persist_rowwise", lambda index, verdict: None),
        ("_has_context", lambda index: False),
        ("_current_device", lambda: 0),
    ):
        monkeypatch.setattr(us, name, stub)
    monkeypatch.setattr(tg, "_persisted", lambda index, slot: None)
    monkeypatch.setattr(tg, "_persist", lambda index, slot, value: None)
    from core import _torchao_stub

    monkeypatch.setattr(_torchao_stub, "torch_is_rocm", lambda: False)
    monkeypatch.setattr(_torchao_stub, "is_stubbed", lambda name: False)
    original = f8t.addmm_float8_unwrapped_inference
    yield
    us.uninstall()
    compile_config._reset_for_tests()
    us._ROWWISE.clear()
    us._FP32_OUT.clear()
    f8t.addmm_float8_unwrapped_inference = original


def _op():
    if not tg.available() or not hasattr(torch.library, "custom_op"):
        pytest.skip(reason = "the op needs Triton and torch.library.custom_op (torch >= 2.4)")
    op = tg._build_op()
    assert op is not None, tg.describe()
    return op


def _operands(
    m = 33,
    k = 64,
    n = 48,
):
    a, sa, b, sb = rf._operands(m, k, n)
    return a, sa, b, sb, (torch.randn(n) * 0.5).to(torch.bfloat16)


def test_compiled_route_is_an_opaque_custom_op():
    # A triton_op is inlined by Inductor, which compiles the kernel with its own static alignment / stride analysis:
    # on the Windows sm_12x wheels that build ran at about half the speed of the same kernel launched by Triton.
    op = _op()
    assert str(op._schema) == SCHEMA
    from torch._library import triton as lib_triton

    inlined = getattr(lib_triton, "triton_ops_to_kernels", {})
    assert "unsloth_studio::fp8_rowwise_gemm_rt" not in inlined
    assert "unsloth_studio::fp8_rowwise_gemm" not in inlined


def test_fake_run_gives_shape_and_dtype():
    op = _op()
    from torch._subclasses.fake_tensor import FakeTensorMode
    with FakeTensorMode():
        a = torch.empty(77, 208, dtype = torch.float8_e4m3fn)
        w = torch.empty(144, 208, dtype = torch.float8_e4m3fn)
        sa, sb = torch.empty(77, 1), torch.empty(144, 1).t()
        out = op(a, sa, w, sb, None, torch.bfloat16, False, True)
        assert out.shape == (77, 144) and out.dtype == torch.bfloat16
        assert op(a, sa, w, sb, None, torch.float16, True, False).dtype == torch.float16


def test_op_runs_the_tuned_kernel_with_the_column_major_weight(monkeypatch):
    op = _op()
    a, sa, b, sb, bias = _operands()
    seen = []

    def eager(a_, sa_, b_, sb_, bias_, dt):
        seen.append((b_.shape, b_.stride(), dt))
        return rf._reference(a_, sa_, b_, sb_, bias_).to(dt)

    monkeypatch.setattr(tg, "eager_gemm", eager)
    out = tg.traced_gemm(a, sa, b, sb, bias, torch.bfloat16, fast_accum = False, acc_fp32 = True)
    assert seen == [(b.shape, b.stride(), torch.bfloat16)]
    assert torch.equal(out, rf._reference(a, sa, b, sb, bias).to(torch.bfloat16))
    assert op is tg._STATE["op"]


@pytest.mark.parametrize("acc_fp32,fast", [(True, False), (True, True), (False, False)])
def test_op_falls_back_to_the_tensorwise_gemm_when_the_kernel_declines(monkeypatch, acc_fp32, fast):
    # Untuned shape inside a CUDA graph capture, an autotune OOM, a failed launch: eager_gemm returns None, and the op
    # runs what the dispatcher runs there (tensorwise GEMM at unit scale + the fp32 row / column epilogue).
    _op()
    calls = []
    monkeypatch.setattr(torch, "_scaled_mm", rf._fake_scaled_mm(False, calls))
    monkeypatch.setattr(tg, "eager_gemm", lambda *args: None)
    a, sa, b, sb, bias = _operands()
    out = tg.traced_gemm(a, sa, b, sb, bias, torch.bfloat16, fast_accum = fast, acc_fp32 = acc_fp32)
    assert calls == ["tensorwise32" if acc_fp32 else "tensorwise"]
    acc = (a.float() @ b.float()).to(torch.float32 if acc_fp32 else torch.bfloat16)
    want = us._scale_epilogue(acc, sa, sb, bias, torch.bfloat16)
    assert torch.equal(out, want)


def test_compiled_graph_calls_the_op_at_run_time(monkeypatch):
    # No graph break, and the kernel decision is made when the graph runs (real tensors), not at trace time.
    op = _op()
    seen = []

    def eager(a_, sa_, b_, sb_, bias_, dt):
        seen.append(type(a_).__name__)
        return rf._reference(a_, sa_, b_, sb_, bias_).to(dt)

    monkeypatch.setattr(tg, "eager_gemm", eager)

    def f(a, sa, w, sb):
        return op(a, sa, w, sb, None, torch.bfloat16, False, True) * 2

    a, sa, b, sb, _ = _operands()
    torch._dynamo.reset()
    cf = torch.compile(f, backend = "aot_eager", fullgraph = True)
    out = cf(a, sa, b.t(), sb)
    assert seen and set(seen) == {"Tensor"}
    assert torch.equal(out, rf._reference(a, sa, b, sb).to(torch.bfloat16) * 2)


@pytest.mark.parametrize("fp32_out", [True, False])
@pytest.mark.parametrize("fast", [True, False])
def test_traced_dispatch_passes_the_accumulate_mode_and_accumulator(monkeypatch, fp32_out, fast):
    calls = rf._fake_card(monkeypatch, (12, 0), rowwise_ok = False)
    monkeypatch.setattr(us, "_fp32_out_runs", lambda index: fp32_out)
    monkeypatch.setattr(tg, "available", lambda: True)
    monkeypatch.setattr(tg, "traced_available", lambda: True)
    monkeypatch.setattr(tg, "eligible", lambda *args: True)
    monkeypatch.setattr(tg, "verify", lambda index, dt: True)
    monkeypatch.setattr(tg, "verified", lambda index, dt: True)
    monkeypatch.setattr(tg, "verify_accuracy", lambda index: True)
    monkeypatch.setattr(tg, "accurate", lambda index, dt, f: True)
    monkeypatch.setattr(tg, "accuracy_pending", lambda index: False)
    monkeypatch.setattr(tg, "card_failed", lambda index: False)
    got = []

    def traced(a, sa, b, sb, bias, dt, **kw):
        got.append(kw)
        return rf._reference(a.t, sa, b, sb, bias).to(dt)

    monkeypatch.setattr(tg, "traced_gemm", traced)
    tq._make_quant_config(tq.TQ_FP8)
    monkeypatch.setattr(us, "_traced", lambda t: True)
    monkeypatch.setattr(us, "_compiling", lambda: True)
    calls.clear()
    a, sa, b, sb = rf._operands(32)
    f8t.addmm_float8_unwrapped_inference(rf._Dev(a), sa, b, sb, torch.bfloat16, use_fast_accum = fast)
    assert got == [{"fast_accum": fast, "acc_fp32": fp32_out}] and calls == []
