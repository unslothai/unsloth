# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A scaled GGUF expert stack (llama.cpp's per-expert `.scale`, NVFP4 / Inkling files) in fp16 training: the grouped
kernel stores its product in x's dtype, so applying the scale after the store let an unscaled product above the
fp16 range overflow to inf even though the scaled product fits."""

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
