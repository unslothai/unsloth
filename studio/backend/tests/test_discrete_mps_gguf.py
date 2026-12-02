# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Numerical and fallback tests for the discrete AMD MPS GGUF kernels."""

import types

import pytest
import torch

from core.inference import (
    diffusion_device,
    metal_rdna,
)

_HAS_MPS = torch.backends.mps.is_available()
_HAS_KERNELS = _HAS_MPS and diffusion_device.has_mps_shader_compiler(torch)


def _synthetic_q2k_blocks(
    N: int,
    K: int,
    seed: int = 1,
):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 84), dtype = np.uint8)
    buf[:, :16] = rng.integers(0, 256, size = (n_sb, 16), dtype = np.uint8)
    buf[:, 16:80] = rng.integers(0, 256, size = (n_sb, 64), dtype = np.uint8)
    d = rng.uniform(0.005, 0.04, size = (n_sb, 1)).astype(np.float16)
    dmin = rng.uniform(0.005, 0.04, size = (n_sb, 1)).astype(np.float16)
    buf[:, 80:82] = d.view(np.uint8)
    buf[:, 82:84] = dmin.view(np.uint8)
    return buf.reshape(-1)


def _synthetic_q4k_blocks(
    N: int,
    K: int,
    seed: int = 2,
):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 144), dtype = np.uint8)
    d = rng.uniform(0.002, 0.02, size = (n_sb, 1)).astype(np.float16)
    dmin = rng.uniform(0.002, 0.02, size = (n_sb, 1)).astype(np.float16)
    buf[:, 0:2] = d.view(np.uint8)
    buf[:, 2:4] = dmin.view(np.uint8)
    buf[:, 4:16] = rng.integers(0, 256, size = (n_sb, 12), dtype = np.uint8)
    buf[:, 16:144] = rng.integers(0, 256, size = (n_sb, 128), dtype = np.uint8)
    return buf.reshape(-1)


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (17, 130, 512, True),  # exercises 64x128 kernel (M <= 64)
        (130, 260, 1024, True),  # exercises 128x128 double-buffered split-K (single split)
        (129, 256, 4352, False),  # exercises 128x128 multi-split across K > 4096 (17 superblocks)
    ],
)
def test_metal_rdna_q2k_linear_accuracy(monkeypatch, M, N, K, with_bias):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(1)
    q_np = _synthetic_q2k_blocks(N, K, seed = 1)
    deq_np = gguf.quants.dequantize(q_np, gguf.GGMLQuantizationType.Q2_K).reshape(N, K)
    w_ref = torch.from_numpy(deq_np).to("mps", dtype = torch.float32)

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = gguf.GGMLQuantizationType.Q2_K

    x = torch.randn((M, K), device = "mps", dtype = torch.float32) * 0.5
    x[:, 7] = 100.0  # outlier channel
    bias = torch.randn((N,), device = "mps", dtype = torch.float32) * 0.1 if with_bias else None

    out = metal_rdna.gguf_linear_mps(
        x, raw, bias = bias, compute_dtype = torch.float32, use_torch = False
    )
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9998


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
@pytest.mark.parametrize("qtype_name", ["Q4_K", "Q8_0"])
def test_metal_rdna_q4k_and_q80_accuracy(monkeypatch, qtype_name):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    qtype = getattr(gguf.GGMLQuantizationType, qtype_name)
    M, N, K = 48, 130, 512
    torch.manual_seed(2)
    if qtype_name == "Q4_K":
        q_np = _synthetic_q4k_blocks(N, K, seed = 2)
    else:
        w_f32 = torch.randn((N, K), dtype = torch.float32) * 0.05
        q_np = gguf.quants.quantize(w_f32.numpy(), qtype)
    w_ref = torch.from_numpy(gguf.quants.dequantize(q_np, qtype).reshape(N, K)).to(
        "mps", dtype = torch.float32
    )

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = qtype

    x = torch.randn((M, K), device = "mps", dtype = torch.float32)
    bias = torch.randn((N,), device = "mps", dtype = torch.float32) * 0.1
    out = metal_rdna.gguf_linear_mps(
        x, raw, bias = bias, compute_dtype = torch.float32, use_torch = False
    )
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999


def _synthetic_q3k_blocks(
    N: int,
    K: int,
    seed: int = 3,
):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 110), dtype = np.uint8)
    buf[:, 0:32] = rng.integers(0, 256, size = (n_sb, 32), dtype = np.uint8)  # hmask
    buf[:, 32:96] = rng.integers(0, 256, size = (n_sb, 64), dtype = np.uint8)  # qs
    buf[:, 96:108] = rng.integers(0, 256, size = (n_sb, 12), dtype = np.uint8)  # scales
    d = rng.uniform(0.002, 0.02, size = (n_sb, 1)).astype(np.float16)
    buf[:, 108:110] = d.view(np.uint8)
    return buf.reshape(-1)


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
@pytest.mark.parametrize(
    "M,N,K,with_bias",
    [
        (17, 130, 512, True),  # 64x128 kernel (M <= 64)
        (130, 260, 1024, True),  # 128x128 double-buffered split-K (single split)
        (129, 256, 4352, False),  # 128x128 multi-split across K > 4096 (17 superblocks)
    ],
)
def test_metal_rdna_q3k_linear_accuracy(monkeypatch, M, N, K, with_bias):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    torch.manual_seed(3)
    q_np = _synthetic_q3k_blocks(N, K, seed = 3)
    deq_np = gguf.quants.dequantize(q_np, gguf.GGMLQuantizationType.Q3_K).reshape(N, K)
    w_ref = torch.from_numpy(deq_np).to("mps", dtype = torch.float32)

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = gguf.GGMLQuantizationType.Q3_K

    x = torch.randn((M, K), device = "mps", dtype = torch.float32) * 0.5
    x[:, 11] = 100.0
    bias = torch.randn((N,), device = "mps", dtype = torch.float32) * 0.1 if with_bias else None

    out = metal_rdna.gguf_linear_mps(
        x, raw, bias = bias, compute_dtype = torch.float32, use_torch = False
    )
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9998


def _synthetic_q5k_blocks(
    N: int,
    K: int,
    seed: int = 5,
):
    import numpy as np

    rng = np.random.default_rng(seed)
    n_sb = (N * K) // 256
    buf = np.zeros((n_sb, 176), dtype = np.uint8)
    d = rng.uniform(0.001, 0.01, size = (n_sb, 1)).astype(np.float16)
    dmin = rng.uniform(0.001, 0.01, size = (n_sb, 1)).astype(np.float16)
    buf[:, 0:2] = d.view(np.uint8)
    buf[:, 2:4] = dmin.view(np.uint8)
    buf[:, 4:16] = rng.integers(0, 256, size = (n_sb, 12), dtype = np.uint8)
    buf[:, 16:48] = rng.integers(0, 256, size = (n_sb, 32), dtype = np.uint8)
    buf[:, 48:176] = rng.integers(0, 256, size = (n_sb, 128), dtype = np.uint8)
    return buf.reshape(-1)


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
@pytest.mark.parametrize(
    "qtype_name,M,N,K,with_bias",
    [
        ("Q4_K", 17, 130, 512, True),  # 64x128 kernel
        ("Q4_K", 130, 260, 1024, True),  # 128x128 db split-K (single split)
        ("Q4_K", 129, 256, 4352, False),  # 128x128 db split-K (multi-split > 4096 K)
        ("Q5_K", 17, 130, 512, True),  # 64x128 kernel
        ("Q5_K", 130, 260, 1024, True),  # 128x128 db split-K (single split)
        ("Q5_K", 129, 256, 4352, False),  # 128x128 db split-K (multi-split > 4096 K)
    ],
)
def test_metal_rdna_q4k_q5k_splitk_accuracy(monkeypatch, qtype_name, M, N, K, with_bias):
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    qtype = getattr(gguf.GGMLQuantizationType, qtype_name)
    torch.manual_seed(5)
    q_np = (
        _synthetic_q4k_blocks(N, K, seed = 4)
        if qtype_name == "Q4_K"
        else _synthetic_q5k_blocks(N, K, seed = 5)
    )
    deq_np = gguf.quants.dequantize(q_np, qtype).reshape(N, K)
    w_ref = torch.from_numpy(deq_np).to("mps", dtype = torch.float32)

    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = qtype

    x = torch.randn((M, K), device = "mps", dtype = torch.float32) * 0.5
    x[:, 7] = 100.0  # outlier channel
    bias = torch.randn((N,), device = "mps", dtype = torch.float32) * 0.1 if with_bias else None

    out = metal_rdna.gguf_linear_mps(
        x, raw, bias = bias, compute_dtype = torch.float32, use_torch = False
    )
    assert out is not None
    ref = torch.nn.functional.linear(x, w_ref, bias)
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim = 0).item()
    assert torch.isfinite(out).all()
    assert cos >= 0.9999, f"{qtype_name} ({M},{N},{K}) cos={cos}"


def test_metal_rdna_splitk_superblocks_env(monkeypatch):
    monkeypatch.delenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, raising = False)
    assert metal_rdna._splitk_superblocks() == 4
    monkeypatch.setenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, "16")
    assert metal_rdna._splitk_superblocks() == 16
    for bad in ("0", "65", "abc"):
        monkeypatch.setenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, bad)
        assert metal_rdna._splitk_superblocks() == 4


@pytest.mark.skipif(not _HAS_KERNELS, reason = "Requires live MPS shader compilation")
@pytest.mark.parametrize("qtype_name", ["Q2_K", "Q4_K"])
def test_metal_rdna_128x128_relative_error_bounded(monkeypatch, qtype_name):
    """Cosine similarity hides fp16 accumulation drift; bound the relative Frobenius error instead.
    16-superblock slices measured ~0.93% here, 4-superblock slices ~0.47%."""
    import gguf

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    monkeypatch.delenv(metal_rdna.METAL_RDNA_SPLITK_SB_ENV, raising = False)
    N, K, M = 256, 4096, 256
    gen = _synthetic_q2k_blocks if qtype_name == "Q2_K" else _synthetic_q4k_blocks
    qtype = getattr(gguf.GGMLQuantizationType, qtype_name)
    q_np = gen(N, K, seed = 7)
    w_ref = torch.from_numpy(gguf.quants.dequantize(q_np, qtype).reshape(N, K)).double()
    raw = torch.from_numpy(q_np.copy()).to("mps")
    raw.quant_shape = (N, K)
    raw.quant_type = qtype
    torch.manual_seed(7)
    x = torch.randn((M, K), dtype = torch.float32)
    out = metal_rdna.gguf_linear_mps(x.to("mps"), raw, compute_dtype = torch.float32, use_torch = False)
    assert out is not None
    ref = x.double() @ w_ref.T
    rel = ((out.cpu().double() - ref).norm() / ref.norm()).item()
    assert rel < 7e-3


@pytest.mark.skipif(
    not diffusion_device.has_mps_amd_gemm(torch), reason = "Requires torch-mps-amd r1"
)
def test_patched_mps_gguf_staging_policy(monkeypatch):
    from core.inference.diffusion_speed import fp16_accumulation_scope

    monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "1")
    monkeypatch.setenv("UNSLOTH_MPS_GGUF_TORCH_LINEAR", "1")
    with fp16_accumulation_scope(False):
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 24576, 4096)
        assert metal_rdna._gguf_torch_linear_eligible(torch, "Q8_0", 1024, 4096, 4096)
    with fp16_accumulation_scope(True):
        assert metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 24576, 4096)
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 64, 24576, 4096)
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 28672, 4096)
        monkeypatch.setenv("UNSLOTH_MPS_GGUF_TORCH_LINEAR", "0")
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q2_K", 1024, 24576, 4096)
        assert not metal_rdna._gguf_torch_linear_eligible(torch, "Q8_0", 1024, 4096, 4096)


@pytest.mark.skipif(
    not _HAS_KERNELS or not diffusion_device.has_mps_fp16_accumulation(torch),
    reason = "Requires live AMD MPS r1",
)
@pytest.mark.parametrize("qname", ["Q2_K", "Q8_0"])
def test_patched_mps_staged_gguf_keeps_large_activations_finite(monkeypatch, qname):
    import gguf
    from diffusers.quantizers.gguf.utils import GGUFParameter

    from core.inference.diffusion_speed import fp16_accumulation_scope

    monkeypatch.setenv("UNSLOTH_DIFFUSION_METAL_RDNA", "1")
    monkeypatch.setenv("UNSLOTH_MPS_GGUF_TORCH_LINEAR", "1")
    monkeypatch.setenv("PYTORCH_MPS_AMD_GEMM", "1")
    m, n, k = 257, 256, 1024
    qtype = getattr(gguf.GGMLQuantizationType, qname)
    rng = torch.Generator().manual_seed(58)
    if qname == "Q2_K":
        packed = _synthetic_q2k_blocks(n, k).reshape(n, -1)
    else:
        packed = gguf.quants.quantize((torch.randn(n, k, generator = rng) * 0.01).numpy(), qtype)
    weight = GGUFParameter(torch.from_numpy(packed).to("mps"), quant_type = qtype)
    reference = torch.from_numpy(gguf.quants.dequantize(packed, qtype).reshape(n, k))
    x = torch.randn(m, k, generator = rng) * 0.5
    x[::4, 7] = 9e5
    bias = torch.randn(n, generator = rng)
    expected = torch.nn.functional.linear(x, reference, bias)
    x = x.to("mps")
    bias = bias.to("mps")
    with fp16_accumulation_scope(qname == "Q2_K"):
        assert metal_rdna._gguf_torch_linear_eligible(torch, qname, m, n, k)
        actual = metal_rdna.gguf_linear_mps(x, weight, bias).cpu()
        staged = metal_rdna._gguf_torch_linear(
            metal_rdna._get_lib(), x, weight.as_tensor(), bias, qname, n, k
        ).cpu()
    torch.testing.assert_close(actual, staged, rtol = 0, atol = 0)
    assert torch.isfinite(actual).all()
    assert (actual - expected).norm() / expected.norm() < 0.0015


def test_gguf_install_leaves_original_forward_without_shader_compiler(monkeypatch):
    from diffusers.quantizers.gguf.utils import GGUFLinear
    from core.inference._metal_rdna_common import MetalLibrary

    monkeypatch.setenv("UNSLOTH_MPS_DISCRETE", "1")
    monkeypatch.delattr(torch.mps, "compile_shader", raising = False)
    library = MetalLibrary("unused")
    monkeypatch.setattr(metal_rdna, "_get_lib", library.get)
    original = GGUFLinear.forward
    assert not metal_rdna.install_metal_rdna_gguf(types.SimpleNamespace())
    assert GGUFLinear.forward is original
