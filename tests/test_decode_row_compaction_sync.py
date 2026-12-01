# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The per step live-row check of decode row compaction (UNSLOTH_DECODE_COMPACT_ROWS) must not block the
host on CUDA: until the first compaction it runs every decode step, also in calls that never compact.
torch.cuda.set_sync_debug_mode turns each blocking device to host read into an error."""

import os
import types

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

import unsloth.models._decode_row_compaction as R

ROWS = 32
STEPS = 40

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(R.__file__).startswith(here)


def _compactor(device):
    from transformers.cache_utils import StaticLayer

    layer = StaticLayer(max_cache_len = 64)
    kv = (
        torch.arange(ROWS, dtype = torch.float32, device = device)
        .view(ROWS, 1, 1, 1)
        .expand(ROWS, 1, 1, 8)
    )
    layer.update(kv.clone(), kv.clone(), {"cache_position": torch.tensor([0], device = device)})
    cache = types.SimpleNamespace(layers = [layer])
    model = torch.nn.Module()
    model.config = types.SimpleNamespace(is_encoder_decoder = False)
    model.generation_config = types.SimpleNamespace()
    compactor = R.RowCompactor(model, {})
    assert compactor.refusal is None
    kwargs = dict(
        input_ids = torch.ones(ROWS, 1, dtype = torch.long, device = device),
        past_key_values = cache,
    )
    return compactor, cache, kwargs


def test_check_without_compaction_does_not_sync():
    device = torch.device("cuda")
    compactor, cache, kwargs = _compactor(device)
    compactor._record(torch.zeros(ROWS, dtype = torch.bool, device = device))
    assert compactor.step(kwargs) is None  # first step: validates the cache layout on the host
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for _ in range(STEPS):
            assert compactor.step(kwargs) is None
            compactor._record(torch.zeros(ROWS, dtype = torch.bool, device = device))
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    assert compactor.compactions == 0 and compactor.last is None

    # Rows that finish are still dropped, a step or so later, and only finished rows are dropped.
    done = torch.zeros(ROWS, dtype = torch.bool, device = device)
    done[::2] = True
    done[1:12:2] = True
    compactor._record(done)
    live = (~compactor.done).nonzero().flatten().tolist()
    for _ in range(8):
        inputs = compactor.step(kwargs)
        torch.cuda.synchronize()
        if compactor.compactions:
            break
    assert compactor.compactions == 1
    assert compactor.state.count == R.bucket(len(live)) < ROWS
    rows = compactor.state.rows.tolist()
    assert set(live) <= set(rows)
    assert inputs is not None and inputs["input_ids"].shape[0] == compactor.state.count
    keys = cache.layers[0].keys
    assert keys.shape[0] == compactor.state.count
    assert keys[:, 0, 0, 0].tolist() == [float(r) for r in rows]
