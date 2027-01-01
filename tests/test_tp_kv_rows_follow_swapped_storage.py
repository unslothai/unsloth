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
