# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
import importlib.util
import os
import types

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def N(monkeypatch):
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    from unsloth.kernels import nvfp4

    monkeypatch.setattr(nvfp4, "_IS_HIP", False)
    monkeypatch.setattr(nvfp4, "_fused_env", lambda: ("auto", None))
    monkeypatch.setattr(nvfp4, "_FLASHINFER_CACHE", {})
    monkeypatch.setattr(nvfp4, "_weight_capability", lambda packed: (12, 0))
    return nvfp4


def _unswizzle(sf, n, k_sf):
    # Mirrors flashinfer.gemm.gemm_bf16_fp4._unswizzle_sf_128x4 (FlashInfer 0.7.6).
    pad = (k_sf + 3) // 4
    rows = torch.arange(n)[:, None]
    cols = torch.arange(k_sf)[None, :]
    offset = (
        ((rows // 128) * pad + cols // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (cols % 4)
    )
    return sf.view(torch.uint8).reshape(-1)[offset]


def _weight(
    n,
    k,
    gs = 7.3,
    seed = 0,
):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), dtype = torch.uint8, generator = g)
    scale = (torch.rand(n, k // 16, generator = g) * 3 + 0.01).to(torch.float8_e4m3fn)
    return packed, scale, torch.tensor([gs])


def _fake_mm(N, calls):
    def mm_bf16_fp4(a, b, sf, alpha, backend):
        calls.append(backend)
        n, k = b.shape[0], b.shape[1] * 2
        scale = _unswizzle(sf, n, k // 16).view(torch.float8_e4m3fn)
        W = N._nvfp4_dequantize_torch(b, scale, torch.ones(1), torch.float32)
        return ((a.float() @ W.t()) * alpha).to(a.dtype)

    return mm_bf16_fp4


@pytest.mark.parametrize("n, k", [(128, 128), (256, 4096), (384, 2048), (100, 48)])
def test_swizzle_is_the_inverse_of_flashinfer_layout(N, n, k):
    _, scale, _ = _weight(n, k)
    sf = N._swizzle_128x4(scale, n, k // 16)
    assert sf.numel() == ((n + 127) // 128) * ((k // 16 + 3) // 4) * 512
    assert torch.equal(_unswizzle(sf, n, k // 16), scale.view(torch.uint8))


@pytest.mark.parametrize("M", [1, 4, 16])
def test_operands_reproduce_the_dense_forward(N, monkeypatch, M):
    calls = []
    monkeypatch.setattr(N, "_FLASHINFER", _fake_mm(N, calls))
    packed, scale, gs = _weight(256, 512)
    X = torch.randn(M, 512, dtype = torch.bfloat16)
    Y = N._nvfp4_matmul_fwd_flashinfer(X, packed, scale, gs)
    ref = X.float() @ N._nvfp4_dequantize_torch(packed, scale, gs, torch.float32).t()
    assert calls == ["cute-dsl-native"] and Y.dtype == torch.bfloat16
    torch.testing.assert_close(Y.float(), ref, rtol = 1e-2, atol = 1e-2)


def test_a_flashinfer_refusal_turns_the_route_off(N, monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError("unsupported")

    monkeypatch.setattr(N, "_FLASHINFER", refuse)
    packed, scale, gs = _weight(128, 256)
    X = torch.randn(2, 256, dtype = torch.bfloat16)
    assert N._nvfp4_matmul_fwd_flashinfer(X, packed, scale, gs) is None
    assert N._flashinfer_mm() is False


def _shape_cached_mm(N, capturing, message):
    # Stands in for FlashInfer's native runner: compiled entries are per shape, and a cold shape
    # refuses to compile while the stream is capturing (raised before any launch).
    compiled, calls = set(), []
    dense = _fake_mm(N, [])

    def mm_bf16_fp4(a, b, sf, alpha, backend):
        if a.shape[0] not in compiled:
            if capturing[0]:
                raise RuntimeError(message)
            compiled.add(a.shape[0])
        calls.append(a.shape[0])
        return dense(a, b, sf, alpha, backend)

    return mm_bf16_fp4, calls


@pytest.mark.parametrize(
    "message",
    [
        "Warm cute-dsl-native for this shape before graph capture",
        "Warm the native W4A16 grouped tactic before capture",
        "Warm the native W4A16 prefetch tactic before capture",
    ],
)
def test_a_cold_shape_during_capture_keeps_the_route(N, monkeypatch, message):
    capturing = [False]
    mm, calls = _shape_cached_mm(N, capturing, message)
    monkeypatch.setattr(N, "_FLASHINFER", mm)
    monkeypatch.setattr(N, "_capturing_on", lambda X: capturing[0])
    packed, scale, gs = _weight(128, 256)
    run = lambda M: N._nvfp4_matmul_fwd_flashinfer(
        torch.randn(M, 256, dtype = torch.bfloat16), packed, scale, gs
    )
    assert run(1) is not None  # eager: compiles M=1
    capturing[0] = True
    assert run(2) is None  # cold M=2 during capture: this call falls back
    assert N._FLASHINFER is mm
    assert run(1) is not None  # warmed M=1 still takes the native route during capture
    capturing[0] = False
    assert run(2) is not None  # an eager call warms M=2
    assert calls == [1, 1, 2] and N._FLASHINFER is mm


@pytest.mark.parametrize(
    "error, capturing",
    [
        (RuntimeError("Warm cute-dsl-native for this shape before graph capture"), False),
        (RuntimeError("different backend failure"), True),
        (ValueError("Warm cute-dsl-native for this shape before graph capture"), True),
        (
            type("Sub", (RuntimeError,), {})("Warm the native W4A16 grouped tactic before capture"),
            True,
        ),
    ],
)
def test_other_errors_still_turn_the_route_off(N, monkeypatch, error, capturing):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(N, "_FLASHINFER", fail)
    monkeypatch.setattr(N, "_capturing_on", lambda X: capturing, raising = False)
    packed, scale, gs = _weight(128, 256)
    X = torch.randn(2, 256, dtype = torch.bfloat16)
    assert N._nvfp4_matmul_fwd_flashinfer(X, packed, scale, gs) is None
    assert N._FLASHINFER is False


def test_capturing_on_is_false_for_cpu_inputs(N):
    assert N._capturing_on(torch.randn(2, 256)) is False


def test_operands_are_cached_and_rebuilt_on_in_place_writes(N):
    packed, scale, gs = _weight(128, 256)
    first = N._flashinfer_operands(packed, scale, gs)
    assert N._flashinfer_operands(packed, scale, gs) is first
    gs.mul_(2.0)
    second = N._flashinfer_operands(packed, scale, gs)
    assert second is not first
    torch.testing.assert_close(second[1], 1.0 / gs)
    scale.copy_((scale.float() * 0.5).to(torch.float8_e4m3fn))
    third = N._flashinfer_operands(packed, scale, gs)
    assert torch.equal(_unswizzle(third[0], 128, 16), scale.view(torch.uint8))
    retired = N._FLASHINFER_CACHE[id(scale)][6]
    assert retired[0] is first and retired[1] is second
    assert N._flashinfer_operands(packed.clone(), scale, gs) is not third


@pytest.mark.parametrize("gs", [0.0, float("inf"), float("nan")])
def test_bad_global_scale_stays_dense(N, gs):
    packed, scale, g = _weight(128, 256, gs = gs)
    assert N._flashinfer_operands(packed, scale, g) is None


def test_inference_tensor_weights_stay_dense(N):
    with torch.inference_mode():
        packed, scale, gs = _weight(128, 256)
    assert N._flashinfer_operands(packed, scale, gs) is None
    assert N._flashinfer_operands(packed, scale, gs) is None


def test_out_of_memory_propagates_and_keeps_the_route(N, monkeypatch):
    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(N, "_FLASHINFER", oom)
    packed, scale, gs = _weight(128, 256)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        N._nvfp4_matmul_fwd_flashinfer(torch.randn(2, 256, dtype = torch.bfloat16), packed, scale, gs)
    assert N._FLASHINFER is oom


def test_nan_block_scale_stays_dense(N):
    packed, scale, gs = _weight(128, 256)
    scale.view(torch.uint8)[3, 2] = 0x7F
    assert N._flashinfer_operands(packed, scale, gs) is None


def _route(
    N,
    monkeypatch,
    rows = 1,
    cap = (12, 0),
    dtype = torch.bfloat16,
    mode = "auto",
    n = 256,
    k = 512,
    available = True,
    weight = None,
):
    calls = []
    monkeypatch.setattr(N, "_FLASHINFER", _fake_mm(N, calls) if available else False)
    monkeypatch.setattr(N, "_fused_env", lambda: (mode, None))
    monkeypatch.setattr(N, "_weight_capability", lambda packed: cap)
    packed, scale, gs = weight or _weight(n, k)
    X = torch.randn(rows, k).to(dtype)
    Y = N._nvfp4_matmul_fwd_flashinfer(X, packed, scale, gs)
    assert (Y is not None) == bool(calls)
    return bool(calls)


def test_routes_decode_rows_on_sm120(N, monkeypatch):
    assert _route(N, monkeypatch, rows = 1)
    assert _route(N, monkeypatch, rows = 16)
    assert _route(N, monkeypatch, cap = (12, 1))


@pytest.mark.parametrize(
    "kw",
    [
        {"rows": 17},
        {"cap": (10, 0)},
        {"cap": (8, 9)},
        {"dtype": torch.float16},
        {"mode": "0"},
        {"available": False},
        {"n": 192},
        {"k": 192},
    ],
    ids = lambda kw: "-".join(f"{a}={b}" for a, b in kw.items()),
)
def test_everything_else_keeps_the_triton_or_dense_path(N, monkeypatch, kw):
    assert not _route(N, monkeypatch, **kw)


def test_float32_block_scales_keep_the_triton_path(N, monkeypatch):
    packed, scale, gs = _weight(256, 512)
    assert not _route(N, monkeypatch, weight = (packed, scale.float(), gs))


def test_off_unless_opted_in(N, monkeypatch):
    monkeypatch.setattr(N, "_FLASHINFER", None)
    monkeypatch.delenv("UNSLOTH_NVFP4_FLASHINFER", raising = False)
    assert N._flashinfer_mm() is False


def test_opt_in_without_flashinfer_installed_is_off(N, monkeypatch):
    monkeypatch.setattr(N, "_FLASHINFER", None)
    monkeypatch.setenv("UNSLOTH_NVFP4_FLASHINFER", "1")
    if importlib.util.find_spec("flashinfer") is not None:
        pytest.skip(reason = "flashinfer is installed, so the missing-package branch cannot run here")
    assert N._flashinfer_mm() is False


def _has_sm120_flashinfer():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        return False
    try:
        from flashinfer import mm_bf16_fp4  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.gpu
@pytest.mark.skipif(not _has_sm120_flashinfer(), reason = "needs sm_120 / sm_121 and FlashInfer")
@pytest.mark.parametrize("M", [1, 2, 7, 16, 17])
@pytest.mark.parametrize("n, k", [(1024, 4096), (4096, 12288), (12288, 4096)])
def test_sm120_matches_dense(N, monkeypatch, M, n, k):
    monkeypatch.setattr(N, "_FLASHINFER", None)
    monkeypatch.setenv("UNSLOTH_NVFP4_FLASHINFER", "1")
    packed, scale, gs = (t.cuda() for t in _weight(n, k, gs = 7.3, seed = M))
    X = torch.randn(3, M, k, device = "cuda", dtype = torch.bfloat16)[1]
    before = N._FLASHINFER_CALLS["fwd"]
    Y = N._nvfp4_matmul_fwd(X, packed, scale, gs)
    ref = X.float() @ N._nvfp4_dequantize_torch(packed, scale, gs, torch.float32).t()
    assert N._FLASHINFER_CALLS["fwd"] == before + (M <= 16)
    err = (Y.float() - ref).norm() / ref.norm()
    assert err < 1e-2, err


@pytest.mark.gpu
@pytest.mark.skipif(not _has_sm120_flashinfer(), reason = "needs sm_120 / sm_121 and FlashInfer")
def test_sm120_first_call_holds_no_large_temporary(N, monkeypatch):
    monkeypatch.setattr(N, "_FLASHINFER", None)
    monkeypatch.setenv("UNSLOTH_NVFP4_FLASHINFER", "1")
    n = k = 4096
    packed, scale, gs = (t.cuda() for t in _weight(n, k))
    X = torch.randn(16, k, device = "cuda", dtype = torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    before = N._FLASHINFER_CALLS["fwd"]
    N._nvfp4_matmul_fwd(X, packed, scale, gs)
    torch.cuda.synchronize()
    assert N._FLASHINFER_CALLS["fwd"] == before + 1
    # The dense bf16 weight is n * k * 2 bytes; the cache build must stay far below it.
    assert torch.cuda.max_memory_allocated() - base < n * k * 2 // 8
