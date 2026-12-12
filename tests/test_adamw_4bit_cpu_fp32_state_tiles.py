# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""optim = "adamw_4bit_unsloth", embedding_bits=32 on CPU: the float32-state step works in bounded flat tiles
and builds the rounding index only for bfloat16 weights, bit identical to the whole-tensor update."""

import pytest
import torch

from unsloth.optimizers import adamw_4bit as A

TILE = 1 << 18
ARGS = (0.9, 0.999, 1e-8, 0.99999, 1e-3, 1.0 / 0.0316)


def _whole(p, g, m, v, seed, base):
    """The untiled update: float32 math on the full tensor, stochastic rounding keyed by base + flat index."""
    b1, b2, eps, wd_factor, step_size, inv = ARGS
    gg = g.float()
    m.mul_(b1).add_(gg, alpha = 1.0 - b1)
    v.mul_(b2).addcmul_(gg, gg, value = 1.0 - b2)
    x = p.float() * wd_factor - step_size * m / (v.sqrt() * inv + eps)
    idx = torch.arange(base, base + p.numel(), dtype = torch.int64).view(p.shape)
    A._round_to(p, x, idx, seed)


def _same(a, b):
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cpu_fp32_state_step_is_tiled_and_bitwise(monkeypatch, dtype):
    torch.manual_seed(0)
    shape = (3 * TILE // 256 + 7, 256)  # several tiles plus a partial one
    p0 = torch.randn(shape).to(dtype)
    g = (torch.randn(shape) * 0.03).to(dtype)
    m0, v0 = torch.randn(shape) * 0.01, torch.rand(shape) * 1e-4
    ref = [p0.clone(), g, m0.clone(), v0.clone()]
    _whole(*ref, seed = 1234, base = 5)

    seen, aranges = [], []
    rounding, arange = A._round_to, torch.arange

    def spy_round(p, x, idx, seed):
        seen.append(x.numel())
        return rounding(p, x, idx, seed)

    def spy_arange(*a, **k):
        aranges.append(a)
        return arange(*a, **k)

    monkeypatch.setattr(A, "_round_to", spy_round)
    monkeypatch.setattr(torch, "arange", spy_arange)
    out = [p0.clone(), g, m0.clone(), v0.clone()]
    A._step_32bit_torch(*out, *ARGS, 1234, 5)
    monkeypatch.undo()
    for a, b in zip(out, ref):
        assert _same(a, b)
    if dtype == torch.bfloat16:
        assert seen and max(seen) <= TILE
    else:
        assert not aranges  # no int64 index for weights that are not stochastically rounded


def test_cpu_fp32_state_step_noncontiguous_matches_whole():
    torch.manual_seed(1)
    p0 = torch.randn(TILE // 128 + 3, 512).to(torch.bfloat16).T
    g = (torch.randn(p0.shape) * 0.03).to(torch.bfloat16)
    m0, v0 = torch.zeros(p0.shape), torch.zeros(p0.shape)
    ref = [p0.clone(), g, m0.clone(), v0.clone()]
    _whole(*ref, seed = 7, base = 0)
    out = [p0.clone(), g, m0.clone(), v0.clone()]
    A._step_32bit_torch(*out, *ARGS, 7, 0)
    for a, b in zip(out, ref):
        assert _same(a, b)
