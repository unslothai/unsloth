# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A scaled GGUF expert stack (llama.cpp's per-expert `.scale`, NVFP4 / Inkling files) in fp16: the grouped kernel
stores in x's dtype, so scaling its output overflowed where the scaled product fits, and scaling its input alone
flushes small rows times small scales into fp16 subnormals."""

import pytest
import torch

from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp


def _param(scale):
    cls = gp.gguf_expert_param_class()
    if cls is None:
        pytest.skip("this unsloth_zoo cannot keep GGUF expert stacks packed")
    t = ref.GGML_TYPE_IDS["Q8_0"]
    blocks = torch.zeros((2, 32, ref.row_bytes(t, 128)), dtype = torch.uint8)
    return cls(
        blocks, ggml_type = t, packed_cols = 128, packed_dtype = torch.float16, packed_scales = scale
    )


def _ones_kernel(x, packed, ggml_type, shape, counts, transpose_b):
    # The zoo kernel's contract: accumulate in float32, store in x.dtype. Every weight is 1.
    E, N, K = shape
    w = torch.ones((N, K))
    return (x.float() @ (w.t() if transpose_b else w)).to(x.dtype)


@pytest.mark.parametrize("transpose_b", [True, False])
def test_scaled_fp16_expert_product_does_not_overflow(monkeypatch, transpose_b):
    ops = gp.gguf_ops()
    monkeypatch.setattr(
        gp, "gguf_ops", lambda: type(ops)(**{**vars(ops), "grouped_mm": _ones_kernel})
    )
    param = _param(torch.tensor([0.25, 0.5]))
    width = 128 if transpose_b else 32
    # Each unscaled output is 96,000, past fp16's 65,504; scaled it is 24,000 or 48,000.
    value = 96000.0 / width
    x = torch.full((3, width), value, dtype = torch.float16)
    counts = torch.tensor([1, 2])
    out = param.packed_grouped_mm(x, counts, transpose_b)
    assert out.shape == (3, 32 if transpose_b else 128)
    want = torch.tensor([0.25, 0.5, 0.5])[:, None] * 96000.0
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), want.expand_as(out), rtol = 2e-3, atol = 0)


def _patch_kernel(monkeypatch, kernel = _ones_kernel):
    ops = gp.gguf_ops()
    monkeypatch.setattr(gp, "gguf_ops", lambda: type(ops)(**{**vars(ops), "grouped_mm": kernel}))


@pytest.mark.parametrize("transpose_b", [True, False])
def test_small_fp16_rows_and_scales_keep_precision(monkeypatch, transpose_b):
    _patch_kernel(monkeypatch)
    param = _param(torch.tensor([4e-3, 8e-3]))
    width = 128 if transpose_b else 32
    torch.manual_seed(0)
    # x * s ~ 4e-6 is an fp16 subnormal (6 significant bits); the summed output ~1.3e-4 is normal.
    x = ((torch.rand(3, width) + 0.5) * 1e-3).half()
    out = param.packed_grouped_mm(x, torch.tensor([1, 2]), transpose_b)
    scale = torch.tensor([4e-3, 8e-3, 8e-3], dtype = torch.float64)[:, None]
    want = x.double().sum(1, keepdim = True) * scale
    torch.testing.assert_close(out.double(), want.expand_as(out), rtol = 1e-3, atol = 0)


def test_small_fp16_rows_with_large_weights_do_not_overflow(monkeypatch):
    # 128 inputs of 2^-10, scale 0.25, weights 1024: the scaled product is 32. Lifting the row max to ~1 would
    # store 65,536 (inf) in fp16 before taking the lift back.
    def kernel(x, *args):
        return (_ones_kernel(x.float() * 1024, *args)).to(x.dtype)

    _patch_kernel(monkeypatch, kernel)
    x = torch.full((3, 128), 2.0**-10, dtype = torch.float16)
    out = _param(torch.tensor([0.25, 0.25])).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert torch.equal(out, torch.full_like(out, 32.0))


def test_zero_scale_and_zero_rows_give_zeros(monkeypatch):
    _patch_kernel(monkeypatch)
    x = torch.zeros(3, 128, dtype = torch.float16)
    x[0] = 1
    out = _param(torch.tensor([0.0, 0.5])).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert torch.equal(out, torch.zeros_like(out))


def test_bf16_scales_the_input(monkeypatch):
    seen = []

    def kernel(x, *args):
        seen.append(x)
        return _ones_kernel(x, *args)

    _patch_kernel(monkeypatch, kernel)
    x = torch.ones(3, 128, dtype = torch.bfloat16)
    out = _param(torch.tensor([0.25, 0.5])).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert torch.equal(seen[0][:, 0], torch.tensor([0.25, 0.5, 0.5], dtype = torch.bfloat16))
    assert torch.equal(out[:, 0], torch.tensor([32.0, 64.0, 64.0], dtype = torch.bfloat16))


def test_unscaled_stack_passes_x_through(monkeypatch):
    seen = []

    def kernel(x, *args):
        seen.append(x)
        return _ones_kernel(x, *args)

    ops = gp.gguf_ops()
    monkeypatch.setattr(gp, "gguf_ops", lambda: type(ops)(**{**vars(ops), "grouped_mm": kernel}))
    x = torch.randn(3, 128, dtype = torch.float16)
    _param(None).packed_grouped_mm(x, torch.tensor([1, 2]), True)
    assert seen[0] is x
