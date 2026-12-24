# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""CUDA-graph decode over transformers' own ring buffer sliding window (position p in slot p % window, device
counter): one graph serves the filling, full and wrapping window."""

import os
import sys
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)
import unsloth.models._generic_decode_graphs as GG

from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_generic_decode_graphs import GEMMA3, _both, _fresh, _generate, _ids, host  # noqa: E402, F401

pytestmark = pytest.mark.skipif(
    not GG._SLOT_RING_LAYERS, reason = "this transformers has no ring buffer sliding window"
)
WINDOW = 8


@pytest.fixture(scope = "module")
def gemma3():
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_pretrained(
        GEMMA3, dtype = torch.float32, sliding_window = WINDOW
    ).eval()


@pytest.mark.parametrize(
    "bsz,pad,length", [(1, 0, 3), (2, 2, 5), (1, 0, WINDOW - 1), (2, 1, WINDOW), (1, 0, 12)]
)
def test_one_graph_replays_past_several_wraps(host, gemma3, bsz, pad, length):
    new = 4 * WINDOW
    s = _both(gemma3, *_ids(gemma3, bsz, length, pad), new)
    assert not s["refusals"], s
    assert s["captures"] == 1 and s["validations"] == 1 and s["replays"] == new - 2, s


def test_a_kept_cache_starts_the_next_call_empty(host, gemma3):
    first, second = _ids(gemma3, 2, 9, 1), _ids(gemma3, 2, 4)
    _fresh(gemma3)
    want = _generate(gemma3, *second, False, 3 * WINDOW)
    _generate(gemma3, *first, True, 3 * WINDOW)
    assert torch.equal(_generate(gemma3, *second, True, 3 * WINDOW), want)


def test_a_step_can_be_undone_and_rerun(host):
    cls = GG._SLOT_RING_LAYERS[0]
    g = torch.Generator().manual_seed(0)
    states = lambda n: (torch.randn(2, 3, n, 8, generator = g), torch.randn(2, 3, n, 8, generator = g))
    layer = cls(max_cache_len = 64, sliding_window = 4)
    layer.update(*states(3))
    cache = types.SimpleNamespace(layers = [layer])
    for _ in range(9):
        assert GG._window_reason(cache, 1) is None and not GG._window_fills(cache, 1)
        assert GG._window_state(cache) == ("slots",)
        host_state = GG._host_state(cache)
        step, snapshot = states(1), GG._snapshot(cache)
        layer.update(*step)
        assert GG._host_state_reason(host_state, GG._host_state(cache), 1) is None
        keys, values, count = layer.keys.clone(), layer.values.clone(), int(layer.cumulative_length)
        GG._restore(snapshot)
        assert int(layer.cumulative_length) == count - 1
        layer.update(*step)
        assert torch.equal(layer.keys, keys) and torch.equal(layer.values, values)
        assert int(layer.cumulative_length) == count
