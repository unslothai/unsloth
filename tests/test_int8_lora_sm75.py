# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import math

import pytest
import torch

from real_accelerator import has_real_cuda

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not has_real_cuda()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability() < (7, 5)
        or not hasattr(torch, "_int_mm"),
        reason = "needs an NVIDIA GPU with int8 tensor cores and torch._int_mm",
    ),
]

IL = pytest.importorskip("unsloth.kernels.int8_lora")
if IL.triton is None:
    pytest.skip(
        "needs Triton: the sm_75 scale epilogue and weight dequant are Triton kernels",
        allow_module_level = True,
    )

NATIVE = torch.cuda.get_device_capability() >= (
    8,
    0,
)


@pytest.fixture
def sm75(monkeypatch):
    index = torch.cuda.current_device()
    monkeypatch.setattr(IL, "_ARCH", {index: IL._arch_for((7, 5))})
    # the 16-bit input gradient (UNSLOTH_INT8_LORA_SM75_DGRAD=0); int8_dgrad below turns the int8 one on
    monkeypatch.setattr(IL, "_SM75_INT8_DGRAD", False)
    IL.reset_int8_lora_stats()
    IL.clear_int8_lora_cache()
    yield
    IL.clear_int8_lora_cache()


def _inputs(
    M,
    N,
    K,
    dtype,
    seed = 0,
):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    x = torch.randn((M, K), device = "cuda", generator = g)
    cols = torch.randperm(K, device = "cuda", generator = g)[: max(1, K // 64)]
    x[:, cols] *= 20.0
    w = torch.randn((N, K), device = "cuda", generator = g) * 0.02
    dy = torch.randn((M, N), device = "cuda", generator = g) * 1e-3
    return x.to(dtype), w.to(dtype), dy.to(dtype)


def _rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def test_arch_rule():
    a = IL._arch_for((7, 5))
    assert a.cublas and a.rowq_one_pass and not a.prefetch_off
    for cap in ((8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0)):
        assert not IL._arch_for(cap).cublas


@pytest.mark.parametrize("M, N, K", [(2048, 6144, 2048), (4100, 2048, 6144), (2051, 1040, 2560)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_forward_and_dgrad(sm75, M, N, K, dtype):
    x, w, dy = _inputs(M, N, K, dtype)
    delta = (torch.randn((M, N), device = "cuda") * 0.01).to(dtype)
    wq, ws = IL.quantize_weight(w)
    xq, xs = IL.quantize_rotated_rows(x)
    y = IL._mm(xq, xs, wq, ws, delta, dtype)
    dx = IL.int8_lora_dgrad(dy, wq, ws, None, None)
    assert IL.INT8_LORA_STATS["fwd_int_mm"] == 1
    ref = x.double() @ w.double().t() + delta.double()
    assert _rel(y, ref) < 0.03
    w_deq = IL.dequantize_weight(wq, ws, torch.float32)
    assert _rel(dx, dy.double() @ w_deq.double()) < (2e-3 if dtype == torch.float16 else 1e-2)
    assert _rel(dx, dy.double() @ w.double()) < 0.03
    if NATIVE:
        IL._ARCH.clear()
        xq0, xs0 = IL.quantize_rotated_rows(x)
        y0 = IL._mm(xq0, xs0, wq, ws, delta, dtype)
        w0 = IL.dequantize_weight(wq, ws, dtype)
        IL._ARCH[torch.cuda.current_device()] = IL._arch_for((7, 5))
        assert int((xq0.int() - xq.int()).abs().max()) <= 1
        assert float((xq0 != xq).float().mean()) < (0.01 if dtype == torch.float16 else 0.05)
        tol = 5e-3 if dtype == torch.float16 else 1.5e-2
        assert _rel(y, y0) < tol and _rel(IL.dequantize_weight(wq, ws, dtype), w0) < tol


def test_negative_control(sm75):
    x, w, _ = _inputs(2048, 1024, 2048, torch.float16)
    wq, ws = IL.quantize_weight(w)
    xq, xs = IL.quantize_rotated_rows(x)
    ref = x.double() @ w.double().t()
    assert _rel(IL._mm(xq, xs, wq, ws, None, torch.float16), ref) < 0.03
    xq_bad, xs_bad = IL.quantize_rows_scaled(x, torch.ones(2048, device = "cuda"))
    assert _rel(IL._mm(xq_bad, xs_bad, wq, ws, None, torch.float16), ref) > 0.5


def test_nan_rows_and_large_activations(sm75):
    w = torch.randn((2048, 2048), device = "cuda", dtype = torch.float16) * 0.02
    wq, ws = IL.quantize_weight(w)
    x = torch.randn((2048, 2048), device = "cuda", dtype = torch.float16)
    x[3, 7] = float("nan")
    y = IL._mm(*IL.quantize_rotated_rows(x), wq, ws, None, torch.float16)
    assert torch.isnan(y[3]).all() and not torch.isnan(y[4]).any()
    x = torch.full((2048, 2048), 6000.0, device = "cuda", dtype = torch.float16)
    y = IL._mm(*IL.quantize_rotated_rows(x), wq, ws, None, torch.float32)
    ref = x.double() @ w.double().t()
    assert torch.isfinite(y).all() and _rel(y, ref) < 0.03


def test_state_dgrad_uses_resident_master(sm75):
    x, w, dy = _inputs(2048, 2048, 2048, torch.float16)
    state = IL.Int8LoRABaseState(w)
    state.refresh(w)
    IL.reset_int8_lora_stats()
    state.matmul(x, w)
    assert IL.INT8_LORA_STATS["fwd_int_mm"] == 1
    dx = state.dgrad(dy, w)
    assert IL.INT8_LORA_STATS["dgrad"] == 0 and IL.INT8_LORA_STATS["dgrad_16bit"] == 1
    assert torch.equal(dx, dy @ w)
    dx2 = state.dgrad(dy, None)
    assert IL.INT8_LORA_STATS["dgrad"] == 1
    assert _rel(dx2, dy.double() @ w.double()) < 0.03


def test_autograd_linear(sm75):
    x, w, _ = _inputs(2048, 1024, 2048, torch.float16)
    lin = torch.nn.Linear(2048, 1024, bias = True, device = "cuda", dtype = torch.float16)
    with torch.no_grad():
        lin.weight.copy_(w)
    lin.weight.requires_grad_(False)
    lin.bias.requires_grad_(False)
    ref_y = torch.nn.functional.linear(x.double(), w.double(), lin.bias.double())
    IL.attach_int8_lora_base(lin, offload = False)
    xg = x.clone().requires_grad_(True)
    y = lin(xg)
    y.float().pow(2).mean().backward()
    assert IL.INT8_LORA_STATS["fwd_int_mm"] >= 1 and IL.INT8_LORA_STATS["dgrad"] == 1
    assert _rel(y, ref_y) < 0.03
    gy = 2 * ref_y / ref_y.numel()
    assert _rel(xg.grad, gy @ w.double()) < 0.05


def test_kill_switch_and_shape_refusals(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (7, 5))
    monkeypatch.setattr(IL, "_SM75", True)
    assert IL.int8_lora_supported(torch.device("cuda")) is None
    monkeypatch.setattr(IL, "_SM75", False)
    assert "UNSLOTH_INT8_LORA_SM75=0" in IL.int8_lora_supported(torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (7, 0))
    assert IL.int8_lora_supported(torch.device("cuda")) is not None


def test_shapes_fit_int_mm():
    from unsloth.kernels import fp8_lora

    lin = torch.nn.Linear(256, 132, bias = False, device = "cuda", dtype = torch.float16)
    lin.weight.requires_grad_(False)
    assert "multiple of 16" in fp8_lora.eligible_base(lin)
    assert IL._MIN_ROWS > 16


@pytest.mark.parametrize("M", [1, 5, 16, 17])
def test_few_rows(sm75, M):
    x, w, _ = _inputs(M, 1024, 2048, torch.float16)
    wq, ws = IL.quantize_weight(w)
    y = IL._mm(*IL.quantize_rotated_rows(x), wq, ws, None, torch.float16)
    assert y.shape == (M, 1024) and _rel(y, x.double() @ w.double().t()) < 0.03


def test_row_strided_input(sm75):
    x, w, _ = _inputs(2048, 1024, 2048, torch.float16)
    wide = torch.zeros((2048, 2048 + 128), device = "cuda", dtype = torch.float16)
    wide[:, :2048] = x
    xs_view = wide[:, :2048]
    assert not xs_view.is_contiguous()
    q0, s0 = IL.quantize_rotated_rows(x)
    q1, s1 = IL.quantize_rotated_rows(xs_view)
    assert torch.equal(q0, q1) and torch.equal(s0, s1)


# Int8 input gradient on sm_75 (default; UNSLOTH_INT8_LORA_SM75_DGRAD=0 turns it off): torch._int_mm + register FWHT.
def test_int8_dgrad_default_on():
    import subprocess, sys
    code = "import unsloth.kernels.int8_lora as m; print(m._SM75_INT8_DGRAD)"
    for env, want in ((None, "True"), ("0", "False"), ("1", "True")):
        e = {
            k: v for k, v in __import__("os").environ.items() if k != "UNSLOTH_INT8_LORA_SM75_DGRAD"
        }
        if env is not None:
            e["UNSLOTH_INT8_LORA_SM75_DGRAD"] = env
        out = subprocess.run([sys.executable, "-c", code], env = e, capture_output = True, text = True)
        assert out.stdout.strip().splitlines()[-1] == want, out.stderr[-2000:]


@pytest.fixture
def int8_dgrad(sm75, monkeypatch):
    monkeypatch.setattr(IL, "_SM75_INT8_DGRAD", True)


def _unrotate(
    acc,
    s,
    log_g,
    delta = None,
    out_dtype = torch.float32,
):
    M, K = acc.shape
    out = torch.empty((M, K), device = acc.device, dtype = out_dtype)
    d = delta if delta is not None else out
    bm = IL._UNROT_BLOCK_M
    IL._int8_unrotate_epilogue_kernel[((M + bm - 1) // bm, K // IL.GROUP)](
        acc,
        s,
        d,
        out,
        M,
        K,
        d.stride(0),
        HAS_D = delta is not None,
        INV_SQRT_G = 1.0 / math.sqrt(IL.GROUP),
        G = IL.GROUP,
        LOG_G = log_g,
        BLOCK_M = bm,
    )
    return out


def test_fwht_matches_hadamard_matmul():
    g = torch.Generator(device = "cuda").manual_seed(0)
    M, K = 100, 1024
    acc = torch.randint(-(2**24), 2**24, (M, K), device = "cuda", dtype = torch.int32, generator = g)
    s = torch.rand((M,), device = "cuda", generator = g) + 0.5
    h = IL._hadamard_pm1("cuda", torch.float64) / math.sqrt(IL.GROUP)
    ref = ((acc.double() * s.double()[:, None]).view(M, K // IL.GROUP, IL.GROUP) @ h).view(M, K)
    fp32 = ((acc.float() * s[:, None]).view(M, K // IL.GROUP, IL.GROUP) @ h.float()).view(M, K)
    out = _unrotate(acc, s, IL.GROUP.bit_length() - 1)
    # at least as accurate as the fp32 matmul it replaces
    assert _rel(out, ref) <= max(_rel(fp32, ref), 1e-7) and _rel(out, ref) < 1e-6
    # negative control: without the butterfly stages the result is the rotated value
    assert _rel(_unrotate(acc, s, 0), ref) > 0.5


@pytest.mark.parametrize("M, N, K", [(2048, 6144, 2048), (4100, 2048, 6144), (2051, 1040, 2560)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cached_t", [False, True])
def test_int8_dgrad(int8_dgrad, M, N, K, dtype, cached_t):
    _, w, dy = _inputs(M, N, K, dtype)
    delta = (torch.randn((M, K), device = "cuda") * 1e-4).to(dtype)
    wq, ws = IL.quantize_weight(w)
    wqt = IL._fp8.fp8_transpose(wq) if cached_t else None
    dx = IL.int8_lora_dgrad(dy, wq, ws, wqt, delta)
    assert IL.INT8_LORA_STATS["dgrad_int_mm"] == 1 and dx.dtype == dtype and dx.shape == (M, K)
    w_deq = IL.dequantize_weight(wq, ws, torch.float32).double()
    ref = dy.double() @ w_deq + delta.double()
    assert _rel(dx, ref) < 0.03
    assert _rel(dx, dy.double() @ w.double() + delta.double()) < 0.04
    # the same codes, the same int32 product: the un-rotation alone separates it from the native int8 dgrad
    if NATIVE:
        IL._ARCH.clear()
        dx0 = IL.int8_lora_dgrad(dy, wq, ws, None, delta)
        IL._ARCH[torch.cuda.current_device()] = IL._arch_for((7, 5))
        assert _rel(dx, dx0) < (2e-3 if dtype == torch.float16 else 1e-2)


@pytest.mark.parametrize("M", [1, 5, 16, 17])
def test_int8_dgrad_few_rows(int8_dgrad, M):
    _, w, dy = _inputs(M, 1024, 2048, torch.float16)
    wq, ws = IL.quantize_weight(w)
    dx = IL.int8_lora_dgrad(dy, wq, ws, None, None)
    assert dx.shape == (M, 2048) and _rel(dx, dy.double() @ w.double()) < 0.04


def test_int8_dgrad_nan_row(int8_dgrad):
    _, w, dy = _inputs(2048, 1024, 2048, torch.float16)
    wq, ws = IL.quantize_weight(w)
    dy[3, 7] = float("nan")
    dx = IL.int8_lora_dgrad(dy, wq, ws, None, None)
    assert torch.isnan(dx[3]).all() and torch.isfinite(dx[4:]).all()


def test_int8_dgrad_state_and_kill_switch(sm75, monkeypatch):
    x, w, dy = _inputs(2048, 2048, 2048, torch.float16)
    state = IL.Int8LoRABaseState(w)
    state.refresh(w)
    IL.reset_int8_lora_stats()
    monkeypatch.setattr(IL, "_SM75_INT8_DGRAD", False)
    assert torch.equal(state.dgrad(dy, w), dy @ w)
    assert IL.INT8_LORA_STATS["dgrad_int_mm"] == 0 and IL.INT8_LORA_STATS["dgrad_16bit"] == 1
    monkeypatch.setattr(IL, "_SM75_INT8_DGRAD", True)
    dx = state.dgrad(dy, w)  # on: the resident master no longer short-circuits to 16 bit
    assert IL.INT8_LORA_STATS["dgrad_int_mm"] == 1 and IL.INT8_LORA_STATS["dgrad_16bit"] == 1
    assert _rel(dx, dy.double() @ w.double()) < 0.04
    delta = torch.zeros((2048, 2048), device = "cuda", dtype = torch.float16)
    state.dgrad_accum(dy, w, delta)
    assert IL.INT8_LORA_STATS["dgrad_int_mm"] == 2


def test_int8_dgrad_row_chunks_are_bit_identical(int8_dgrad, monkeypatch):
    _, w, dy = _inputs(1000, 1024, 2048, torch.float16)
    delta = (torch.randn((1000, 2048), device = "cuda") * 1e-4).half()
    wq, ws = IL.quantize_weight(w)
    whole = IL.int8_lora_dgrad(dy, wq, ws, None, delta)
    monkeypatch.setattr(IL, "_DGRAD_ACC_BYTES", (1024 + 4 * 2048) * 96)
    assert torch.equal(IL.int8_lora_dgrad(dy, wq, ws, None, delta), whole)
    assert IL.INT8_LORA_STATS["dgrad_int_mm_chunked"] == 1


def test_int8_dgrad_low_free_memory_shrinks_chunks(int8_dgrad, monkeypatch):
    M, N, K = 4100, 2048, 6144
    _, w, dy = _inputs(M, N, K, torch.float16)
    delta = (torch.randn((M, K), device = "cuda") * 1e-4).half()
    wq, ws = IL.quantize_weight(w)
    monkeypatch.setattr(IL, "_DGRAD_QUERY_BYTES", 0)
    whole = IL.int8_lora_dgrad(dy, wq, ws, None, delta)
    assert IL.INT8_LORA_STATS["dgrad_int_mm_chunked"] == 0
    seen = []

    def tight(device):
        seen.append(device)
        return 4 * (N + 4 * K) * 1000

    monkeypatch.setattr(IL, "_free_device_bytes", tight)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = IL.int8_lora_dgrad(dy, wq, ws, None, delta)
    transient = torch.cuda.max_memory_allocated() - base
    assert seen and IL.INT8_LORA_STATS["dgrad_int_mm_chunked"] == 1
    assert torch.equal(out, whole)
    assert transient <= M * K * 2 + N * K + 992 * (N + 4 * K) + (2 << 20)


def _wide_codes(M, R, C):
    # Every int8 code is +-127 on the reduced dim, so an int32 sum overflows above 133,144 terms.
    a = torch.zeros((M, R), device = "cuda", dtype = torch.float16)
    a[:, :: IL.GROUP] = 1  # rotates to a constant row: all codes 127
    b = torch.zeros((C, R), device = "cuda", dtype = torch.float16)
    b[:, :: IL.GROUP] = 1
    return a, b


@pytest.mark.parametrize("N", [131072, 139264])
def test_int8_dgrad_wide_reduction_is_exact(int8_dgrad, N):
    # dY all ones, W constant: every dY code is 127 and column 0 of each weight block is 127 in all N rows.
    # W = 2^-10 keeps dX = N / 1024 inside fp16.
    M, K = 32, 256
    dy = torch.ones((M, N), device = "cuda", dtype = torch.float16)
    w = torch.full((N, K), 2.0**-10, device = "cuda", dtype = torch.float16)
    wq, ws = IL.quantize_weight(w)
    dx = IL.int8_lora_dgrad(dy, wq, ws, None, None)
    assert IL.INT8_LORA_STATS["dgrad_int_mm"] == 1
    assert _rel(dx, dy.double() @ w.double()) < 1e-3


@pytest.mark.parametrize("K", [131072, 139264])
def test_forward_wide_reduction_is_exact(sm75, K):
    x, w = _wide_codes(32, K, 128)
    y = IL.int8_lora_fwd(x, *IL.quantize_weight(w))
    assert IL.INT8_LORA_STATS["fwd_int_mm"] == 1
    assert _rel(y, x.double() @ w.double().t()) < 1e-3


def test_wide_layers_keep_the_16bit_base():
    wide = IL._INT32_SAFE_REDUCE + IL.GROUP
    for shape in ((4096, wide), (wide, 4096)):
        lin = torch.nn.Linear(*shape, bias = False, device = "meta", dtype = torch.float16)
        lin.weight.requires_grad_(False)
        assert "int32-safe" in (IL.eligible_base(lin) or "")
    lin = torch.nn.Linear(
        4096, IL._INT32_SAFE_REDUCE, bias = False, device = "meta", dtype = torch.float16
    )
    lin.weight.requires_grad_(False)
    assert "int32-safe" not in (IL.eligible_base(lin) or "")
