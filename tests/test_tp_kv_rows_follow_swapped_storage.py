# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tensor parallel keeps this rank's rows of a K / V scale; offload_layers moves the scale between buffers."""

import types

import pytest
import torch

from unsloth.models import tp_native

ROWS = {"neighbouring rows": (2, 2), "picked rows": torch.tensor([0, 1, 4, 5])}


def _base(rows):
    return types.SimpleNamespace(_unsloth_tp_head_rows = rows)


@pytest.mark.parametrize("rows", ROWS.values(), ids = ROWS)
def test_rows_follow_a_scale_into_another_buffer(rows):
    base = _base(rows)
    scale = torch.nn.Parameter(torch.arange(6.0).view(-1, 1), requires_grad = False)
    first = tp_native._head_rows(base, "weight_scale", scale)
    assert torch.equal(first, tp_native._kv_rows(scale, rows))
    # Kernel caches are keyed on the returned tensor.
    assert tp_native._head_rows(base, "weight_scale", scale) is first

    buffers = [scale.data, torch.arange(6.0).view(-1, 1).clone()]
    buffers[0].fill_(-1)  # the next layer's values
    scale.data = buffers[1]
    moved = tp_native._head_rows(base, "weight_scale", scale)
    assert torch.equal(moved, tp_native._kv_rows(torch.arange(6.0).view(-1, 1), rows))
    assert tp_native._head_rows(base, "weight_scale", scale) is moved


@pytest.mark.parametrize("rows", ROWS.values(), ids = ROWS)
def test_rows_follow_values_loaded_into_the_same_buffer(rows):
    base = _base(rows)
    scale = torch.nn.Parameter(torch.arange(6.0).view(-1, 1), requires_grad = False)
    tp_native._head_rows(base, "weight_scale", scale)
    with torch.no_grad():
        scale.copy_(scale + 100)
    now = tp_native._head_rows(base, "weight_scale", scale)
    assert torch.equal(now, tp_native._kv_rows(scale, rows))


def test_rows_of_an_inference_tensor():
    base = _base((2, 2))
    with torch.inference_mode():
        scale = torch.arange(6.0).view(-1, 1)
        first = tp_native._head_rows(base, "weight_scale", scale)
        assert tp_native._head_rows(base, "weight_scale", scale) is first


class _Proj(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.weight_scale = torch.nn.Parameter(torch.arange(6.0).view(-1, 1), requires_grad = False)
        tp_native._set_head_rows(self, rows)

    def forward(self, x):
        return x + 1, tp_native._head_rows(self, "weight_scale", self._parameters["weight_scale"])


@pytest.mark.parametrize("warm", [True, False], ids = ["eager call first", "compiled first"])
@pytest.mark.parametrize("rows", ROWS.values(), ids = ROWS)
def test_compiled_rows_stay_in_one_graph_and_follow_a_swap(rows, warm):
    torch._dynamo.reset()
    proj, x = _Proj(rows), torch.ones(2)
    first = proj(x)[1] if warm else None
    compiled = torch.compile(proj, backend = "eager", fullgraph = True)
    for _ in range(2):
        got = compiled(x)[1]
        assert torch.equal(got, tp_native._kv_rows(proj.weight_scale, rows))
        assert got is first or not warm
    tp_native.follow_swapped_shards(proj)
    whole = torch.arange(6.0).view(-1, 1)
    for _ in range(2):
        old, proj.weight_scale.data = proj.weight_scale.data, whole.clone()
        old.fill_(-1)
        assert torch.equal(compiled(x)[1], tp_native._kv_rows(whole, rows))


def test_compiled_rows_follow_a_moved_model():
    torch._dynamo.reset()
    proj, x = _Proj((2, 2)), torch.ones(2)
    proj(x)
    compiled = torch.compile(proj, backend = "eager", fullgraph = True)
    compiled(x)
    proj._apply(lambda t: t + 10)
    assert torch.equal(compiled(x)[1], proj(x)[1])
    assert torch.equal(compiled(x)[1], proj.weight_scale[2:4])


def test_a_compiled_chain_keeps_the_rows_of_every_layer_that_stays_on_the_card():
    class Chain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(_Proj((2, 2)) for _ in range(6))

        def forward(self, x):
            held = []
            for layer in self.layers:
                x, rows = layer(x)
                held.append(rows)
            return held

    torch._dynamo.reset()
    chain, x = Chain(), torch.ones(2)
    first = chain(x)
    compiled = torch.compile(chain, backend = "eager", fullgraph = True)
    for _ in range(3):
        assert all(a is b for a, b in zip(compiled(x), first, strict = True))
    for layer in chain.layers[1::2]:
        tp_native.follow_swapped_shards(layer)
    for _ in range(3):
        assert [a is b for a, b in zip(compiled(x), first, strict = True)] == [True, False] * 3
