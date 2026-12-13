# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Per-tensor FP8 weights (FP8BlockQuantLinear backward, dequant fallbacks) decode and scale in one pass:
the same bits as (weight.float() * scale.float()).to(dtype), without the full-size fp32 temporary."""

import pytest

torch = pytest.importorskip("torch")
from real_accelerator import has_real_cuda  # noqa: E402

from unsloth.kernels import fp8 as K  # noqa: E402


def _weight(m, n, device):
    codes = (
        torch.arange(m * n, dtype = torch.int64, device = device) % 256
    )  # every e4m3fn code, NaN included
    return codes.to(torch.uint8).view(m, n).view(torch.float8_e4m3fn)


def _same_bits(a, b):
    nan = torch.isnan(a)
    assert torch.equal(nan, torch.isnan(b))
    width = torch.int16 if a.element_size() == 2 else torch.int32
    assert torch.equal(a[~nan].view(width), b[~nan].view(width))


def test_cpu_keeps_the_torch_expression():
    w = _weight(4096, 1032, "cpu")
    s = torch.tensor(0.37)
    assert not K._per_tensor_dequant_one_pass_ok(w, s, torch.bfloat16)  # CPU
    out = K._blockwise_weight_dequant_any_shape(w, s, [128, 128], torch.bfloat16)
    _same_bits(out, (w.float() * s).to(torch.bfloat16))


requires_cuda = pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU")
# _per_tensor_dequant_one_pass_ok declines ROCm on purpose, so the one-pass route never runs there.
requires_nvidia = pytest.mark.skipif(
    not has_real_cuda() or torch.version.hip is not None, reason = "the one-pass route is NVIDIA only"
)


@requires_nvidia
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("m, n", [(4096, 1032), (2049, 3000), (14336, 4096)])
def test_one_pass_matches_the_two_pass_expression_bitwise(monkeypatch, dtype, scale_dtype, m, n):
    calls = []
    real = K._per_tensor_dequant_one_pass
    monkeypatch.setattr(K, "_per_tensor_dequant_one_pass", lambda *a: calls.append(1) or real(*a))
    w = _weight(m, n, "cuda")
    for value in (0.0123, 3.7e-5, 448.0, 1.0, 200.0):
        s = torch.tensor(value, dtype = scale_dtype, device = "cuda")
        for scale in (s, s.view(1, 1), s.view(1)):
            out = K._blockwise_weight_dequant_any_shape(w, scale, [128, 128], dtype)
            ref = (w.to(torch.float32) * scale.float()).to(dtype)
            assert out.shape == ref.shape and out.dtype == dtype
            _same_bits(out, ref)
    assert len(calls) == 15, "the one-pass route did not run"


@requires_cuda
def test_small_and_trainable_weights_keep_the_torch_expression(monkeypatch):
    calls = []
    monkeypatch.setattr(K, "_per_tensor_dequant_one_pass", lambda *a: calls.append(1))
    s = torch.tensor(0.5, device = "cuda")
    small = _weight(1024, 1024, "cuda")
    big = _weight(4096, 1032, "cuda")
    K._blockwise_weight_dequant_any_shape(small, s, [128, 128], torch.bfloat16)
    K._blockwise_weight_dequant_any_shape(big, s.cpu(), [128, 128], torch.bfloat16)
    trainable = torch.tensor(0.5, device = "cuda", requires_grad = True)
    out = K._blockwise_weight_dequant_any_shape(big, trainable, [128, 128], torch.bfloat16)
    assert out.requires_grad and calls == []
