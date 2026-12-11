# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DoRA factored norm (unsloth/kernels/dora.py) bfloat16 mm.dtype guard on pre-Ampere CUDA GPUs (CC < 8.0).

cuBLAS rejects bfloat16 inputs with a float32 output on CUDA devices below compute capability 8.0
(CUDABlas.cpp gemm_internal<at::BFloat16, float>: "gemm input type at::BFloat16 and output type float
is only supported for CUDA devices with compute capability 8.0 or higher", e.g. T4 sm_75, V100 sm_70).
On CC < 8.0, a bfloat16 weight must take the chunked float32 GEMM; float16 and CC >= 8.0 keep mm.dtype."""

import importlib.util
import os
import sys

import pytest
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PATH = os.path.join(_ROOT, "unsloth", "kernels", "dora.py")


@pytest.fixture
def mod():
    spec = importlib.util.spec_from_file_location("_unsloth_kernels_dora_bf16_cc", _PATH)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize(
    "capability, expected",
    [
        ((7, 0), False),
        ((7, 5), False),
        ((8, 0), True),
        ((8, 6), True),
        ((9, 0), True),
    ],
)
def test_bf16_mm_out_dtype_capability_gate(mod, monkeypatch, capability, expected):
    seen = []

    def fake_cap(device = None):
        seen.append(device)
        return capability

    monkeypatch.setattr(torch.cuda, "get_device_capability", fake_cap)
    dev = torch.device("cuda", 1)
    assert mod._bf16_mm_out_dtype(dev) is expected
    assert seen == [dev]


def test_bf16_mm_out_dtype_cpu_device_returns_true(mod):
    assert mod._bf16_mm_out_dtype(torch.device("cpu")) is True


@pytest.mark.parametrize("w_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bf16_supported", [False, True])
def test_bf16_mm_out_dtype_fallback_on_pre_ampere(mod, monkeypatch, w_dtype, bf16_supported):
    monkeypatch.setattr(mod, "_MM_OUT_DTYPE", True)
    monkeypatch.setattr(mod, "_fp16_accumulation", lambda: False)
    monkeypatch.setattr(mod, "_bf16_mm_out_dtype", lambda device: bf16_supported)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True), raising = False)
    calls = []
    real_mm = torch.mm

    def spy_mm(*args, **kwargs):
        if "out_dtype" in kwargs:
            calls.append(args[0].dtype)
            return real_mm(args[0].float(), args[1].float())
        return real_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "mm", spy_mm)

    torch.manual_seed(0)
    W = (torch.randn(64, 128) * 0.02).to(w_dtype)
    A, B = torch.randn(8, 128) / 128**0.5, torch.randn(64, 8) * 1e-2
    norm = mod.factored_dora_weight_norm(W, A, B, 2.0, torch.float32)
    fallback = w_dtype == torch.bfloat16 and not bf16_supported
    assert calls == ([] if fallback else [w_dtype])
    ref = torch.linalg.vector_norm(W.double() + 2.0 * (B.double() @ A.double()), dim = 1)
    assert ((norm.double() - ref).abs() / ref).max().item() < 1e-5


def test_bf16_mm_out_dtype_is_compile_clean(mod):
    def f(x):
        return x * 2 if mod._bf16_mm_out_dtype(x.device) else x + 1

    torch._dynamo.reset()
    out = torch.compile(f, fullgraph = True, backend = "eager")(torch.full((2,), 3.0))
    assert out.tolist() == [6.0, 6.0]
    if torch.cuda.is_available():
        torch._dynamo.reset()
        x_cuda = torch.full((2,), 3.0, device = "cuda")
        expected = (
            [6.0, 6.0] if torch.cuda.get_device_capability(x_cuda.device)[0] >= 8 else [4.0, 4.0]
        )
        assert torch.compile(f, fullgraph = True, backend = "eager")(x_cuda).tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA required")
@pytest.mark.parametrize("w_dtype", [torch.float16, torch.bfloat16])
def test_cuda_pre_ampere_skips_bf16_mm_out_dtype(mod, monkeypatch, w_dtype):
    if not mod._MM_OUT_DTYPE:
        pytest.skip("torch.mm out_dtype unavailable on this build/device")
    # Force past _dora_cross_kernel (sm >= 8.0) and simulate a T4 (sm_75) on any CUDA device.
    monkeypatch.setattr(mod, "_fp16_accumulation", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (7, 5))
    calls = []
    real_mm = torch.mm

    def spy_mm(*args, **kwargs):
        if "out_dtype" in kwargs:
            calls.append(args[0].dtype)
        return real_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "mm", spy_mm)

    torch.manual_seed(0)
    W = (torch.randn(64, 128, device = "cuda") * 0.02).to(w_dtype)
    A = torch.randn(8, 128, device = "cuda") / 128**0.5
    B = torch.randn(64, 8, device = "cuda") * 1e-2
    norm = mod.factored_dora_weight_norm(W, A, B, 2.0, torch.float32)
    assert calls == ([] if w_dtype == torch.bfloat16 else [torch.float16])
    ref = torch.linalg.vector_norm(W.double() + 2.0 * (B.double() @ A.double()), dim = 1)
    assert ((norm.double() - ref).abs() / ref).max().item() < 1e-5
