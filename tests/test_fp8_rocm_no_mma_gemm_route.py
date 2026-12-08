# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""Block FP8 GEMMs on ROCm archs without fp8 matrix cores run as dequant + 16-bit matmul.

Triton 3.5+ compiles fp8e4nv on every AMD arch by emulation, so the dequant routing that keeps pre-sm89 CUDA off the
fp8 GEMM no longer fired on gfx11 / gfx10 / CDNA2, and torchao's autotuned block GEMM compiled candidate configs for
every new row count: a LoRA step on an FP8 checkpoint never finished on gfx1100 / gfx1151. CDNA3 / CDNA4 / RDNA4 keep
the fp8 GEMM; CUDA routing is unchanged."""

import types

import pytest
import torch

from unsloth.kernels import fp8

BLOCK = [128, 128]


@pytest.fixture(autouse = True)
def _clear_caches():
    fp8._fp8_device_lacks_kernel.cache_clear()
    fp8._rocm_fp8_mma_arch.cache_clear()
    yield
    fp8._fp8_device_lacks_kernel.cache_clear()
    fp8._rocm_fp8_mma_arch.cache_clear()


def _simulate(
    monkeypatch,
    hip,
    gcn_arch = None,
    capability = (11, 0),
):
    monkeypatch.setattr(torch.version, "hip", hip)
    if not hip:
        monkeypatch.setattr(torch, "__version__", str(torch.__version__).split("+")[0])
        monkeypatch.setattr(
            torch.version, "__version__", str(torch.__version__).split("+")[0], raising = False
        )
    props = types.SimpleNamespace(gcnArchName = gcn_arch or "", name = "simulated")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a, **k: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    # Triton 3.5+ lists fp8e4nv on every AMD arch.
    monkeypatch.setattr(fp8, "_rocm_fp8e4nv_kernel_supported", lambda device: True)


@pytest.mark.parametrize(
    "gcn_arch, lacks",
    [
        ("gfx1100", True),  # RX 7900 XTX (RDNA3)
        ("gfx1151", True),  # Strix Halo (RDNA3.5)
        ("gfx1030", True),  # RX 6900 XT (RDNA2)
        ("gfx90a:sramecc+:xnack-", True),  # MI210 / MI250X (CDNA2)
        ("gfx942:sramecc+:xnack-", False),  # MI300X
        ("gfx950", False),  # MI350X / MI355X
        ("gfx1200", False),  # RX 9060 XT (RDNA4)
        ("gfx1201", False),  # R9700 / RX 9070 XT (RDNA4)
    ],
)
def test_rocm_fp8_mma_by_arch(monkeypatch, gcn_arch, lacks):
    _simulate(monkeypatch, hip = "7.13.0", gcn_arch = gcn_arch)
    assert fp8._fp8_device_lacks_mma(torch.device("cuda", 0)) is lacks


@pytest.mark.parametrize(
    "capability, lacks", [((7, 5), True), ((8, 0), True), ((8, 9), False), ((12, 0), False)]
)
def test_cuda_follows_the_kernel_gate(monkeypatch, capability, lacks):
    _simulate(monkeypatch, hip = None, capability = capability)
    assert fp8._fp8_device_lacks_mma(torch.device("cuda", 0)) is lacks


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
@pytest.mark.parametrize(
    "gcn_arch, route", [("gfx1100", "dequant"), ("gfx1151", "dequant"), ("gfx1201", "gemm")]
)
def test_block_forward_route(monkeypatch, gcn_arch, route):
    torch.manual_seed(0)
    w = (torch.randn(256, 256, device = "cuda") * 0.4).to(torch.float8_e4m3fn)
    s = torch.rand(2, 2, device = "cuda", dtype = torch.float32) + 0.5
    x = torch.randn(512, 256, device = "cuda", dtype = torch.bfloat16)
    # Dequantized on the real device before simulating another arch, so only the routing is under test.
    w_deq = (
        (w.float().reshape(2, 128, 2, 128) * s[:, None, :, None])
        .reshape(256, 256)
        .to(torch.bfloat16)
    )
    calls = []

    def gemm(
        q,
        wq,
        qs,
        ws,
        block_size,
        output_dtype = torch.bfloat16,
    ):
        calls.append("gemm")
        return torch.zeros(q.shape[:-1] + (wq.shape[0],), device = q.device, dtype = output_dtype)

    def dequant(weight, weight_scale, block_size, out_dtype):
        calls.append("dequant")
        return w_deq.to(out_dtype)

    def act_quant(t, block):
        return t.to(torch.float8_e4m3fn), torch.ones(
            t.shape[0], t.shape[1] // block, device = t.device
        )

    _simulate(monkeypatch, hip = "7.13.0", gcn_arch = gcn_arch)
    monkeypatch.setattr(fp8, "fp8_block_matmul", gemm)
    monkeypatch.setattr(fp8, "_blockwise_weight_dequant_any_shape", dequant)
    monkeypatch.setattr(fp8, "can_use_fp8_block_small_m", lambda *a, **k: False)
    monkeypatch.setattr(fp8, "act_quant", act_quant)
    out = fp8.FP8BlockQuantLinear.forward(fp8._NO_CTX(), x, w, s)
    assert calls == [route]
    if route == "dequant":
        ref = x.float() @ w_deq.float().t()
        assert out.dtype == x.dtype
        assert torch.allclose(out.float(), ref, rtol = 2e-2, atol = 2e-1)
