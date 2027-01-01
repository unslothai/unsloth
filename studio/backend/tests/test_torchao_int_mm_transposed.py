# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Transposed int8 weight reaches cuBLASLt uncopied (row-major copy: illegal access on L4, M=4384 K=7168 N=5376)."""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_torchao_patches as patches  # noqa: E402


def _patched(monkeypatch, env = None):
    seen = []

    def out_dtype(op, dtype, a, b):
        seen.append(b)
        return torch.empty(a.shape[0], b.shape[1], dtype = dtype, device = a.device)

    def original(input, mat2):  # pragma: no cover - never called
        raise AssertionError

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: False)
    if env is None:
        monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    else:
        monkeypatch.setenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, env)
    return patches._make_safe_int_mm(module, original), seen


def _operands(
    m = 64,
    k = 128,
    n = 96,
):
    x = torch.empty(m, k, dtype = torch.int8, device = "meta")
    w = torch.empty(n, k, dtype = torch.int8, device = "meta")  # torchao qdata [N, K]
    return x, w


def test_transposed_weight_reaches_the_gemm_uncopied(monkeypatch):
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].stride() == (1, 128), "the column-major weight was copied row-major"


def test_switch_off_restores_the_row_major_copy(monkeypatch):
    fn, seen = _patched(monkeypatch, env = "0")
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].is_contiguous()


def test_other_non_contiguous_weights_are_still_copied(monkeypatch):
    fn, seen = _patched(monkeypatch)
    x, _ = _operands()
    sliced = torch.empty(128, 192, dtype = torch.int8, device = "meta")[
        :, ::2
    ]  # neither layout: must be copied
    fn(x, sliced)
    assert seen[-1].is_contiguous()
    row_major = torch.empty(128, 96, dtype = torch.int8, device = "meta")
    fn(x, row_major)
    assert seen[-1] is row_major


def _rocm(
    monkeypatch,
    parity,
    tag_only = False,
    arch = "gfx1151:sramecc-:xnack-",
):
    import contextlib

    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(gcnArchName = arch),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    if tag_only:
        # AMD SDK / Radeon wheels leave torch.version.hip unset; the ROCm tag is only in __version__.
        monkeypatch.setattr(torch.version, "hip", None, raising = False)
        monkeypatch.setattr(torch, "__version__", "2.11.0+rocm7.13.0", raising = False)
    else:
        monkeypatch.setattr(torch.version, "hip", "6.4", raising = False)
    calls = []

    def fake_parity(out_dtype, device):
        calls.append(device)
        if isinstance(parity, BaseException):
            raise parity
        return parity

    monkeypatch.setattr(patches, "_int_mm_tn_parity", fake_parity)
    return calls


@pytest.mark.parametrize("tag_only", [False, True])
def test_rocm_transposed_weight_reaches_the_gemm_uncopied_after_parity(monkeypatch, tag_only):
    calls = _rocm(monkeypatch, True, tag_only = tag_only)
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    fn(x, w.t())
    assert seen[-1].stride() == (1, 128), "ROCm still copies the transposed int8 weight row-major"
    assert seen[0].stride() == (1, 128)
    assert len(calls) == 1, "the parity check must run once per card, not per GEMM"


@pytest.mark.parametrize("parity", [False, RuntimeError("hipBLASLt: no solution")])
def test_rocm_failed_parity_keeps_the_row_major_copy(monkeypatch, parity):
    calls = _rocm(monkeypatch, parity)
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    fn(x, w.t())
    assert seen[-1].is_contiguous() and seen[0].is_contiguous()
    assert len(calls) == 1, "a failed check is remembered for the card"


def test_rocm_switch_off_keeps_the_row_major_copy_without_a_check(monkeypatch):
    calls = _rocm(monkeypatch, True)
    fn, seen = _patched(monkeypatch, env = "0")
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].is_contiguous()
    assert calls == []


def test_rocm_no_parity_check_inside_a_capture(monkeypatch):
    calls = _rocm(monkeypatch, True)
    capturing = [True]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].is_contiguous() and calls == [], "no check (and no sync) while capturing"
    capturing[0] = False
    fn(x, w.t())
    assert seen[-1].stride() == (1, 128) and len(calls) == 1


def test_cuda_never_runs_the_rocm_parity_check(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch, "__version__", "2.11.0+cu130", raising = False)
    calls = []
    monkeypatch.setattr(patches, "_int_mm_tn_parity", lambda *a: calls.append(a) or False)
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].stride() == (1, 128) and calls == []


def _raising_tn_module(monkeypatch, hip):
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(
        torch, "__version__", "2.11.0+rocm7.13.0" if hip else "2.11.0+cu130", raising = False
    )
    if hip:
        _rocm(monkeypatch, True)
    seen = []

    def out_dtype(op, dtype, a, b):
        seen.append(b)
        if not b.is_contiguous():
            raise RuntimeError("no TN solution for this shape")
        return torch.zeros(a.shape[0], b.shape[1], dtype = dtype)

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: False)
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    return patches._make_safe_int_mm(module, None), seen


def test_rocm_tn_failure_retries_the_exact_row_major_gemm(monkeypatch):
    fn, seen = _raising_tn_module(monkeypatch, "6.4")
    monkeypatch.setattr(torch, "matmul", lambda *a: pytest.fail("fell to the inexact fp32 matmul"))
    x, w = _operands()
    got = fn(x, w.t())
    assert [b.is_contiguous() for b in seen] == [
        False,
        True,
    ], "TN first, then the exact row-major GEMM"
    assert got.dtype == torch.int32
    fn(x, w.t())
    assert [b.is_contiguous() for b in seen[2:]] == [
        True
    ], "a shape whose TN GEMM raised goes row-major for good"


def _oom_module(monkeypatch, fail_row_major):
    _rocm(monkeypatch, True)
    seen = []

    def out_dtype(op, dtype, a, b):
        seen.append(b.is_contiguous())
        if not b.is_contiguous() or fail_row_major:
            raise torch.cuda.OutOfMemoryError("HIP out of memory")
        return torch.zeros(a.shape[0], b.shape[1], dtype = dtype)

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: False)
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    monkeypatch.setattr(torch, "matmul", lambda *a: pytest.fail("an OOM fell to the fp32 matmul"))
    return patches._make_safe_int_mm(module, None), seen


def test_rocm_tn_gemm_oom_propagates(monkeypatch):
    fn, seen = _oom_module(monkeypatch, fail_row_major = False)
    x, w = _operands()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        fn(x, w.t())
    assert seen == [False], "no row-major retry on an OOM"


def test_rocm_alloc_failure_in_the_check_is_not_remembered(monkeypatch):
    calls = _rocm(
        monkeypatch, RuntimeError("CUBLAS_STATUS_ALLOC_FAILED when calling hipblasLtCreate")
    )
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    fn(x, w.t())
    assert seen[-1].is_contiguous() and len(calls) == 2


def test_rocm_cdna5_gfx1250_keeps_the_row_major_copy(monkeypatch):
    calls = _rocm(monkeypatch, True, arch = "gfx1250")
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].is_contiguous() and calls == []


def test_rocm_concurrent_first_calls_check_once(monkeypatch):
    import threading

    gate = threading.Barrier(4)
    calls = _rocm(monkeypatch, True)
    inner = patches._int_mm_tn_parity

    def slow(out_dtype, device):
        import time
        time.sleep(0.05)
        return inner(out_dtype, device)

    monkeypatch.setattr(patches, "_int_mm_tn_parity", slow)
    fn, seen = _patched(monkeypatch)
    x, w = _operands()

    def call():
        gate.wait()
        fn(x, w.t())

    threads = [threading.Thread(target = call) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and all(b.stride() == (1, 128) for b in seen)


def _cpu_out_dtype(op, dtype, a, b):
    return (a.to(torch.int64) @ b.to(torch.int64)).to(dtype)


def test_tn_parity_passes_on_an_exact_gemm():
    assert patches._int_mm_tn_parity(_cpu_out_dtype, torch.device("cpu")) is True


def test_tn_parity_fails_on_a_wrong_gemm():
    def off_by_one(op, dtype, a, b):
        return _cpu_out_dtype(op, dtype, a, b) + 1

    def ignores_the_strides(op, dtype, a, b):
        raw = torch.as_strided(b, b.shape, (b.shape[1], 1))
        return _cpu_out_dtype(op, dtype, a, raw)

    assert patches._int_mm_tn_parity(off_by_one, torch.device("cpu")) is False
    assert patches._int_mm_tn_parity(ignores_the_strides, torch.device("cpu")) is False


def test_tn_parity_hands_the_gemm_a_column_major_weight():
    seen = []

    def spy(op, dtype, a, b):
        seen.append(b)
        return _cpu_out_dtype(op, dtype, a, b)

    patches._int_mm_tn_parity(spy, torch.device("cpu"))
    assert seen and all(not b.is_contiguous() and b.t().is_contiguous() for b in seen)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (torch.cuda.is_available() and patches._is_rocm_torch(torch)),
    reason = "needs a ROCm GPU (hipBLASLt int8)",
)
@pytest.mark.parametrize(
    "m,k,n", [(1031, 5376, 2048), (300, 4096, 4096), (64, 14336, 512), (37, 256, 136)]
)
def test_rocm_transposed_int_mm_is_exact(monkeypatch, m, k, n):
    import importlib

    intmm = None
    for name in patches._TORCHAO_INTMM_MODULES:
        try:
            candidate = importlib.import_module(name)
        except ImportError:
            continue
        if callable(getattr(candidate, "out_dtype", None)) and callable(
            getattr(candidate, "safe_int_mm", None)
        ):
            intmm = candidate
            break
    if intmm is None:
        pytest.skip("torchao has no safe_int_mm here")
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    dev = torch.cuda.current_device()
    arch = str(torch.cuda.get_device_properties(dev).gcnArchName).split(":")[0]
    if arch not in (
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1152",
        "gfx1153",
        "gfx1200",
        "gfx1201",
    ):
        pytest.skip(f"{arch}: TN is taken on RDNA only")
    seen = []
    real = intmm.out_dtype
    probe = types.SimpleNamespace(
        out_dtype = lambda op, dtype, a, b: seen.append(b.is_contiguous()) or real(op, dtype, a, b),
        dynamo_is_compiling = intmm.dynamo_is_compiling,
    )
    fn = patches._make_safe_int_mm(probe, intmm.safe_int_mm)
    g = torch.Generator(device = "cuda").manual_seed(0)
    x = torch.randint(-127, 128, (m, k), dtype = torch.int8, device = "cuda", generator = g)
    w = torch.randint(-127, 128, (n, k), dtype = torch.int8, device = "cuda", generator = g)
    got = fn(x, w.t())
    assert (
        seen[-1] is False
    ), "the GEMM did not run on the transposed view (parity check refused or a retry ran)"
    ref = x.cpu().to(torch.int64) @ w.cpu().to(torch.int64).t()
    assert torch.equal(got.cpu().to(torch.int64), ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA GPU (cuBLASLt int8)")
@pytest.mark.parametrize(
    "m,k,n", [(4384, 7168, 5376), (4128, 5376, 7168), (17, 64, 32), (1024, 14336, 5376)]
)
def test_cuda_transposed_int_mm_is_exact(monkeypatch, m, k, n):
    import importlib

    intmm = None
    for name in patches._TORCHAO_INTMM_MODULES:
        try:
            candidate = importlib.import_module(name)
        except ImportError:
            continue
        if callable(getattr(candidate, "out_dtype", None)) and callable(
            getattr(candidate, "safe_int_mm", None)
        ):
            intmm = candidate
            break
    if intmm is None:
        pytest.skip("torchao has no safe_int_mm here")
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    fn = patches._make_safe_int_mm(
        intmm, getattr(intmm.safe_int_mm, "__unsloth_original__", intmm.safe_int_mm)
    )
    g = torch.Generator(device = "cuda").manual_seed(0)
    x = torch.randint(-127, 128, (m, k), dtype = torch.int8, device = "cuda", generator = g)
    w = torch.randint(-127, 128, (n, k), dtype = torch.int8, device = "cuda", generator = g)
    got = fn(x, w.t())
    torch.cuda.synchronize()
    ref = (x.double() @ w.double().t()).to(torch.int64)
    assert torch.equal(got.to(torch.int64), ref)


def test_off_grid_fallback_returns_on_the_operand_card(monkeypatch):
    fn, _seen = _patched(monkeypatch)
    moved = []

    class _Result:
        def to(self, device):
            moved.append(device)
            return self

    class _Operand:
        def __init__(self, shape):
            self.shape = shape
            self.device = torch.device("cuda", 1)

        def cpu(self):
            return torch.zeros(self.shape, dtype = torch.int8)

    monkeypatch.setattr(torch, "matmul", lambda a, b: _Result())
    fn(_Operand((16, 65)), _Operand((65, 32)))
    assert moved == [torch.device("cuda", 1)]


def test_rocm_cdna_keeps_the_row_major_copy(monkeypatch):
    calls = _rocm(monkeypatch, True, arch = "gfx942:sramecc+:xnack-")
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].is_contiguous() and calls == []


def test_rocm_parity_oom_is_not_remembered(monkeypatch):
    calls = _rocm(monkeypatch, torch.cuda.OutOfMemoryError("busy"))
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    fn(x, w.t())
    assert seen[-1].is_contiguous() and len(calls) == 2


def test_rocm_unknown_capture_state_copies_without_a_check(monkeypatch):
    calls = _rocm(monkeypatch, True)

    def boom():
        raise RuntimeError("no HIP")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", boom)
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].is_contiguous() and calls == []


def test_rocm_small_m_skips_the_row_major_retry(monkeypatch):
    fn, seen = _raising_tn_module(monkeypatch, "6.4")
    monkeypatch.setattr(torch, "matmul", lambda a, b: torch.zeros(a.shape[0], b.shape[1]))
    x, w = _operands(m = 16)
    fn(x, w.t())
    assert len(seen) == 1, "M <= 16 is rejected by _int_mm in either layout: no second int8 call"


def test_tn_parity_covers_a_column_major_activation():
    seen = []

    def spy(op, dtype, a, b):
        seen.append(a.is_contiguous())
        return _cpu_out_dtype(op, dtype, a, b)

    assert patches._int_mm_tn_parity(spy, torch.device("cpu")) is True
    assert False in seen and True in seen


def test_tn_parity_ignores_the_default_device(monkeypatch):
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("meta"), raising = False)
    with torch.device("meta"):
        assert patches._int_mm_tn_parity(_cpu_out_dtype, torch.device("cpu")) is True


def test_tn_parity_rejects_an_fp32_gemm():
    def fp32_gemm(op, dtype, a, b):
        return (a.float() @ b.float()).to(dtype)

    assert patches._int_mm_tn_parity(fp32_gemm, torch.device("cpu")) is False


def test_rocm_row_major_oom_after_a_tn_rejection_propagates_every_time(monkeypatch):
    _rocm(monkeypatch, True)
    seen = []

    def out_dtype(op, dtype, a, b):
        seen.append(b.is_contiguous())
        if not b.is_contiguous():
            raise RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED")
        raise RuntimeError("HIPBLAS_STATUS_ALLOC_FAILED")

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: False)
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    monkeypatch.setattr(
        torch, "matmul", lambda *a: pytest.fail("an allocation failure fell to the fp32 matmul")
    )
    fn = patches._make_safe_int_mm(module, None)
    x, w = _operands()
    for _ in range(2):
        with pytest.raises(RuntimeError, match = "ALLOC_FAILED"):
            fn(x, w.t())
    assert seen == [False, True, True]


def test_rocm_tn_rejection_is_per_row_count(monkeypatch):
    _rocm(monkeypatch, True)
    seen = []

    def out_dtype(op, dtype, a, b):
        seen.append((a.shape[0], b.is_contiguous()))
        if not b.is_contiguous() and a.shape[0] == 40:
            raise RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED")
        return torch.zeros(a.shape[0], b.shape[1], dtype = dtype)

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: False)
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    fn = patches._make_safe_int_mm(module, None)
    _, w = _operands()
    fn(torch.empty(40, 128, dtype = torch.int8, device = "meta"), w.t())
    fn(torch.empty(64, 128, dtype = torch.int8, device = "meta"), w.t())
    assert seen == [(40, False), (40, True), (64, False)]


def test_rocm_check_waits_for_an_eager_call_under_a_dispatch_mode(monkeypatch):
    from torch.utils._python_dispatch import TorchDispatchMode

    class _Passthrough(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            return func(*args, **(kwargs or {}))

    calls = _rocm(monkeypatch, True)
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    with _Passthrough():
        fn(x, w.t())
    assert (
        seen[-1].is_contiguous() and calls == []
    ), "no check (and no cached verdict) inside a dispatch mode"
    fn(x, w.t())
    assert seen[-1].stride() == (1, 128) and len(calls) == 1


def test_rocm_arch_read_from_an_alternate_property_name(monkeypatch):
    calls = _rocm(monkeypatch, True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: types.SimpleNamespace(gcnArchName = "", gcn_arch_name = "gfx1151"),
    )
    fn, seen = _patched(monkeypatch)
    x, w = _operands()
    fn(x, w.t())
    assert seen[-1].stride() == (1, 128) and len(calls) == 1


def test_rocm_tn_rejection_is_per_activation_layout(monkeypatch):
    _rocm(monkeypatch, True)
    seen = []

    def out_dtype(op, dtype, a, b):
        seen.append((a.is_contiguous(), b.is_contiguous()))
        if not b.is_contiguous() and not a.is_contiguous():
            raise RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED")
        return torch.zeros(a.shape[0], b.shape[1], dtype = dtype)

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: False)
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    fn = patches._make_safe_int_mm(module, None)
    _, w = _operands()
    col = torch.empty(128, 64, dtype = torch.int8, device = "meta").t()  # M = 64: kept column-major
    fn(col, w.t())
    fn(torch.empty(64, 128, dtype = torch.int8, device = "meta"), w.t())
    assert seen == [(False, False), (False, True), (True, False)]


def test_rocm_double_failure_fp32_fallback_uses_the_row_major_weight(monkeypatch):
    _rocm(monkeypatch, True)

    def out_dtype(op, dtype, a, b):
        raise RuntimeError("HIPBLAS_STATUS_NOT_SUPPORTED")

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: False)
    monkeypatch.delenv(patches._TORCHAO_INT_MM_TRANSPOSED_ENV, raising = False)
    fn = patches._make_safe_int_mm(module, None)
    layouts = []
    monkeypatch.setattr(
        torch,
        "matmul",
        lambda a, b: layouts.append(b.is_contiguous()) or torch.zeros(a.shape[0], b.shape[1]),
    )
    x, w = _operands()
    fn(x, w.t())
    fn(x, w.t())
    assert layouts == [True, True]


@pytest.mark.parametrize("rows", [1, 8, 16, 17, 64])
def test_a_compiled_graph_pads_short_inputs_and_leaves_the_others_alone(rows):
    """torch._int_mm refuses 16 rows or fewer, and a compiled graph has no fallback."""
    calls = []

    def out_dtype(op, dtype, a, b):
        calls.append((a, a.to(dtype) @ b.to(dtype)))
        return calls[-1][1]

    class OnCard(torch.Tensor):
        device = types.SimpleNamespace(type = "cuda")

    module = types.SimpleNamespace(out_dtype = out_dtype, dynamo_is_compiling = lambda: True)
    fn = patches._make_safe_int_mm(module, lambda input, mat2: None)
    codes = torch.randint(-128, 128, (rows, 64), dtype = torch.int8).as_subclass(OnCard)
    weight = torch.randint(-128, 128, (64, 8), dtype = torch.int8)
    got = fn(codes, weight)

    plain = codes.as_subclass(torch.Tensor)
    assert torch.equal(got.as_subclass(torch.Tensor), plain.int() @ weight.int())
    [(seen, product)] = calls
    if rows <= 16:
        assert seen.shape[0] > 16
    else:  # an extra slice would change every saved graph
        assert seen is codes and got is product
