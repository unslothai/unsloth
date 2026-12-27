# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A GGUF layer that stays on the card for all micro-batches of an update is unpacked once per pass."""

import pytest
import torch

import unsloth  # noqa: F401
from unsloth.kernels import dequant_cache
from unsloth.models import gguf_packed

SHAPE = (48, 64)


class _Ops:
    def __init__(self):
        self.unpacked = 0

    def dequantize(self, packed, ggml_type, shape, dtype):
        self.unpacked += 1
        return packed.view(shape).to(dtype) / 64

    def linear(self, x, packed, ggml_type, shape, bias):
        weight = self.dequantize(packed, ggml_type, shape, x.dtype)
        return torch.nn.functional.linear(x, weight, None if bias is None else bias.to(x.dtype))

    def linear_backward_input(self, x, packed, ggml_type, shape):
        return x @ self.dequantize(packed, ggml_type, shape, x.dtype)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(gguf_packed, "_compute_dtype", lambda x: x.dtype)
    monkeypatch.setattr(dequant_cache, "_WINDOW_GGUF", None)
    ops = _Ops()

    @torch.no_grad()
    def call(
        packed,
        rows = 256,
        transposed = False,
        bias = None,
    ):
        g = torch.Generator().manual_seed(rows)
        x = torch.randn(rows, SHAPE[0 if transposed else 1], generator = g).bfloat16()
        return gguf_packed._packed_matmul(x, packed, 12, SHAPE, None, bias, transposed, ops)

    return ops, call


def _packed(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-9, 9, (SHAPE[0] * SHAPE[1],), dtype = torch.int8, generator = g)


def test_a_layer_is_unpacked_once_until_it_ends(run):
    ops, call = run
    first, second, bias = _packed(0), _packed(1), torch.randn(SHAPE[0])
    calls = [(first, False, None), (second, False, bias), (first, True, None)] * 4
    want = [call(p, transposed = t, bias = b) for p, t, b in calls]
    assert ops.unpacked == 12
    window = dequant_cache._WindowGGUF(torch.device("cpu"), 1 << 20)
    window.begin()
    for end in (window.forward_end, window.backward_end):
        ops.unpacked = 0
        got = [call(p, transposed = t, bias = b) for p, t, b in calls]
        assert ops.unpacked == 2
        assert all(torch.equal(a, b) for a, b in zip(got, want))
        end(None)
        assert not window.entries and window.used == 0
    window.finish()
    ops.unpacked = 0
    call(first)
    call(first)
    assert ops.unpacked == 2 and dequant_cache._WINDOW_GGUF is None


def test_a_changed_weight_is_unpacked_again(run):
    ops, call = run
    packed = _packed(0)
    window = dequant_cache._WindowGGUF(torch.device("cpu"), 1 << 20)
    window.begin()
    call(packed)
    packed.copy_(_packed(1))
    got = call(packed)
    window.finish()
    assert torch.equal(got, call(packed))


def test_little_room_and_short_batches_keep_the_old_path(run):
    ops, call = run
    size = SHAPE[0] * SHAPE[1] * 2
    window = dequant_cache._WindowGGUF(torch.device("cpu"), size)
    window.begin()
    for _ in range(3):
        call(_packed(0), rows = 128)
    assert ops.unpacked == 3 and not window.entries
    first, second = _packed(0), _packed(1)
    for packed in (first, second, first, second):
        call(packed)
    window.finish()
    assert ops.unpacked == 3 + 3  # the first weight once, the second has no room
