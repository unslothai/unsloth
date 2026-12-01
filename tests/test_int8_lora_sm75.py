# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The sm_75 (T4) int8 LoRA base: cuBLAS torch._int_mm forward, cuBLAS block rotation, 16-bit input gradient.
On newer GPUs the sm_75 launch configuration is forced, so the same code is checked against the Triton kernels."""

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
)  # the Triton int8 kernels exist for comparison


@pytest.fixture
def sm75(monkeypatch):
    """Route every int8 call on this device through the sm_75 configuration."""
    index = torch.cuda.current_device()
    monkeypatch.setattr(IL, "_ARCH", {index: IL._arch_for((7, 5))})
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
    x[:, cols] *= 20.0  # outlier channels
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


@pytest.mark.parametrize("M, N, K", [(2048, 6144, 2048), (4100, 2048, 6144), (2051, 1032, 2560)])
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
    # The input gradient is a 16-bit GEMM on the dequantized weight: as close as the weight codes allow.
    w_deq = IL.dequantize_weight(wq, ws, torch.float32)
    assert _rel(dx, dy.double() @ w_deq.double()) < (2e-3 if dtype == torch.float16 else 1e-2)
    assert _rel(dx, dy.double() @ w.double()) < 0.03
    if NATIVE:
        IL._ARCH.clear()  # the Triton kernels on this GPU
        xq0, xs0 = IL.quantize_rotated_rows(x)
        y0 = IL._mm(xq0, xs0, wq, ws, delta, dtype)
        w0 = IL.dequantize_weight(wq, ws, dtype)
        IL._ARCH[torch.cuda.current_device()] = IL._arch_for((7, 5))
        # Same codes up to one step where the 16-bit rotated value rounds across a code boundary.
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
    # Unrotated activations against the rotated weight codes must fail the same bound.
    xq_bad, xs_bad = IL.quantize_rows_scaled(x, torch.ones(2048, device = "cuda"))
    assert _rel(IL._mm(xq_bad, xs_bad, wq, ws, None, torch.float16), ref) > 0.5


def test_nan_rows_and_large_activations(sm75):
    w = torch.randn((2048, 2048), device = "cuda", dtype = torch.float16) * 0.02
    wq, ws = IL.quantize_weight(w)
    x = torch.randn((2048, 2048), device = "cuda", dtype = torch.float16)
    x[3, 7] = float("nan")
    y = IL._mm(*IL.quantize_rotated_rows(x), wq, ws, None, torch.float16)
    assert torch.isnan(y[3]).all() and not torch.isnan(y[4]).any()
    # 6000 * sqrt(128) overflows fp16: the rotation is scaled by 1 / 128 so it never leaves range.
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
    dx = state.dgrad(dy, w)  # resident 16-bit master: the exact weight, no rebuild
    assert IL.INT8_LORA_STATS["dgrad"] == 0 and IL.INT8_LORA_STATS["dgrad_16bit"] == 1
    assert torch.equal(dx, dy @ w)
    dx2 = state.dgrad(dy, None)  # no 16-bit weight: rebuilt from the int8 codes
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
    # torch._int_mm needs K and N multiples of 8 and M > 16: fp8_lora.eligible_base already asks both weight dims
    # for multiples of 16, and calls under _MIN_ROWS rows run the 16-bit GEMM.
    from unsloth.kernels import fp8_lora

    lin = torch.nn.Linear(256, 132, bias = False, device = "cuda", dtype = torch.float16)
    lin.weight.requires_grad_(False)
    assert "multiple of 16" in fp8_lora.eligible_base(lin)
    assert IL._MIN_ROWS > 16


@pytest.mark.parametrize("M", [1, 5, 16, 17])
def test_few_rows(sm75, M):
    # Offloaded masters run int8 at any row count (decode): cuBLAS int8 itself needs more than 16 rows.
    x, w, _ = _inputs(M, 1024, 2048, torch.float16)
    wq, ws = IL.quantize_weight(w)
    y = IL._mm(*IL.quantize_rotated_rows(x), wq, ws, None, torch.float16)
    assert y.shape == (M, 1024) and _rel(y, x.double() @ w.double().t()) < 0.03


def test_row_strided_input(sm75):
    # A column slice of a wider tensor (row stride > K) must quantize like its contiguous copy.
    x, w, _ = _inputs(2048, 1024, 2048, torch.float16)
    wide = torch.zeros((2048, 2048 + 128), device = "cuda", dtype = torch.float16)
    wide[:, :2048] = x
    xs_view = wide[:, :2048]
    assert not xs_view.is_contiguous()
    q0, s0 = IL.quantize_rotated_rows(x)
    q1, s1 = IL.quantize_rotated_rows(xs_view)
    assert torch.equal(q0, q1) and torch.equal(s0, s1)
