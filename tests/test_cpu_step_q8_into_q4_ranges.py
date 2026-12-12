# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Resuming 8-bit CPU step moments into 4-bit slots decodes the 8-bit codes one range at a time. The packed
4-bit state must equal the dense decode bit for bit, and no whole-weight float32 moment may be allocated."""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth.optimizers import adamw_4bit as A
from unsloth.optimizers import cpu_offload_step as C
from unsloth.optimizers.cpu_adamw_lowmem import BLOCK, q8_quantize


def _q8_state(shape, seed):
    g = torch.Generator().manual_seed(seed)
    n = shape[0] * shape[1]
    m = torch.randn(n, generator = g) * 1e-3
    v = torch.rand(n, generator = g) ** 4 * 1e-5
    v[: n // 7] = 0  # never stepped rows
    state = {"step": torch.tensor(5.0)}
    for key, x, signed in (("exp_avg", m, True), ("exp_avg_sq", v, False)):
        codes = torch.empty(n, dtype = torch.uint8)
        absmax = torch.empty(-(-n // BLOCK), dtype = torch.float32)
        q8_quantize(x, codes, absmax, signed)
        state[key], state[key + "_absmax"] = codes.view(shape), absmax
    return state


def _reference(state, shape, eps):
    st = C._new_q4(shape)
    dense = C.float_moments(state)
    A._quantize_4bit(dense["exp_avg"], dense["exp_avg_sq"], st, A._table(), eps, 0)
    return st


def _same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        x, y = a[key], b[key]
        if x.dtype == torch.float32:
            x, y = x.view(torch.int32), y.view(torch.int32)
        assert torch.equal(x, y), key


@pytest.mark.parametrize("columns", ["1", "0"])
@pytest.mark.parametrize("shape", [(64, 384), (3, 384), (40, 256)])
@pytest.mark.parametrize("chunk", [None, 500, 4096])
@pytest.mark.parametrize("float_codes", [False, True])
def test_q8_into_q4_matches_dense_decode(monkeypatch, columns, shape, chunk, float_codes):
    monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_COLUMNS", columns)
    if chunk is not None:
        # Small chunks take the range reader; one 384 row ranges start halfway into a 256 block.
        monkeypatch.setattr(A, "_CHUNK_ROWS_ELEMS", chunk)
    eps = 1e-8
    state = _q8_state(shape, seed = shape[0])
    if float_codes:  # torch's load_state_dict casts codes to the weight dtype
        state = {k: (t.float() if t.dtype == torch.uint8 else t) for k, t in state.items()}
    ref = _reference(state, shape, eps)
    st = C._new_q4(shape)
    C._load_q4(st, state, shape, eps)
    _same(st, ref)


class _Float32Sizes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.largest = 0

    def __torch_dispatch__(
        self,
        func,
        types,
        args = (),
        kwargs = None,
    ):
        out = func(*args, **(kwargs or {}))
        for t in out if isinstance(out, (tuple, list)) else (out,):
            if isinstance(t, torch.Tensor) and t.dtype == torch.float32:
                self.largest = max(self.largest, t.numel())
        return out


def test_q8_into_q4_never_allocates_whole_float32_moments(monkeypatch):
    monkeypatch.setenv("UNSLOTH_ADAMW_4BIT_COLUMNS", "1")
    shape = (512, 4096)
    n = shape[0] * shape[1]
    state = _q8_state(shape, seed = 1)
    st = C._new_q4(shape)
    with _Float32Sizes() as sizes:
        C._load_q4(st, state, shape, 1e-8)
    assert sizes.largest <= A._CHUNK_ROWS_ELEMS + BLOCK < n
