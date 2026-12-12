# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The INT8 LoRA base packer scales and rounds each rotated row chunk in place: same codes and scales as the
out-of-place expression, the input weight untouched, and one FP32 [rows, K] tile allocated per chunk.
CPU only."""

import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth.kernels import int8_lora as IL


def _reference(weight, rows_per_chunk):
    N, K = weight.shape
    h = IL._hadamard_pm1(weight.device, torch.float32) / math.sqrt(IL.GROUP)
    q = torch.empty((N, K), dtype = torch.int8)
    s = torch.empty((N,), dtype = torch.float32)
    for r0 in range(0, N, rows_per_chunk):
        w = weight[r0 : r0 + rows_per_chunk].float()
        wr = (w.view(-1, K // IL.GROUP, IL.GROUP) @ h).view(-1, K)
        amax = wr.abs().amax(1).clamp_min(1e-30)
        q[r0 : r0 + rows_per_chunk] = (
            torch.round(wr * (127.0 / amax)[:, None]).clamp_(-127, 127).to(torch.int8)
        )
        s[r0 : r0 + rows_per_chunk] = amax / 127.0
    return q, s


def _weight(dtype):
    g = torch.Generator().manual_seed(0)
    w = torch.randn(40, IL.GROUP * 3, generator = g)
    w[3] = 0
    w[7] = 0.5
    w[11] *= 1e4
    w[13] = -w[13].abs() * 3
    w[17] = w[17].abs()
    return w.to(dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("grad", [False, True])
def test_codes_and_scales_match_out_of_place(dtype, grad):
    w = _weight(dtype)
    before = w.clone()
    with torch.set_grad_enabled(grad):
        q, s = IL.quantize_weight(w, rows_per_chunk = 16)
    rq, rs = _reference(w, 16)
    assert torch.equal(q, rq)
    assert torch.equal(s, rs)
    assert torch.equal(w, before)


def test_requires_grad_weight_keeps_out_of_place():
    w = _weight(torch.float32).requires_grad_()
    q, s = IL.quantize_weight(w, rows_per_chunk = 16)
    rq, rs = _reference(w.detach(), 16)
    assert torch.equal(q, rq)
    assert torch.equal(s.detach(), rs)


class _CountTiles(TorchDispatchMode):
    """Counts fresh FP32 allocations of numel elements (views and in place ops alias an input: skipped)."""

    def __init__(self, numel):
        super().__init__()
        self.numel = numel
        self.ops = []

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name
        # _unsafe_view is a view whose schema carries no alias annotation.
        aliases = name == "aten::_unsafe_view" or any(
            r.alias_info is not None for r in func._schema.returns
        )
        if (
            isinstance(out, torch.Tensor)
            and out.dtype == torch.float32
            and out.numel() == self.numel
            and not aliases
        ):
            self.ops.append(name)
        return out


def test_one_rotation_tile_per_chunk():
    w = _weight(torch.float32)
    K = w.shape[1]
    # A float32 input skips the cast, so the only [rows, K] FP32 allocation left is the rotation output.
    x = w[:16].clone()
    mode = _CountTiles(16 * K)
    with torch.no_grad(), mode:
        IL.quantize_weight(x, rows_per_chunk = 16)
    assert mode.ops == ["aten::mm"], mode.ops
