# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Row compaction through Unsloth's own generate() (unsloth_base_fast_generate) over the growable KV cache,
on the host with test_growable_kv_cache's stand-in graphs: the cache grows while rows are compacted."""

import os
import sys

import pytest
import torch

import unsloth  # noqa: F401  (must precede transformers)

import unsloth.models._decode_row_compaction as R
import unsloth.models._generic_decode_graphs as GG
import unsloth.models._kv_cache as KV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_growable_kv_cache import host, llama  # noqa: E402,F401

ROWS = 32
NEW = 40


def _ids():
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(3, 1000, (ROWS, 6), generator = g)
    mask = torch.ones_like(ids)
    ids[0, :2] = 0
    mask[0, :2] = 0
    return ids, mask


def _gen(model, eos):
    ids, mask = _ids()
    GG.release(model)
    model.__dict__.pop(GG._ATTR, None)
    torch.manual_seed(5)
    with torch.inference_mode():
        return model.generate(
            input_ids = ids,
            attention_mask = mask,
            max_new_tokens = NEW,
            do_sample = False,
            pad_token_id = 0,
            eos_token_id = eos,
        )


@pytest.fixture
def eos(llama):
    os.environ["UNSLOTH_DECODE_COMPACT_ROWS"] = "0"
    try:
        probe = _gen(llama, None)[:, 6:]
    finally:
        os.environ.pop("UNSLOTH_DECODE_COMPACT_ROWS", None)
    # Early stops (before the 16-slot bucket fills), so the cache grows after rows were compacted.
    return sorted({int(probe[r, 1 + r % 6]) for r in range(0, ROWS, 2)})


def test_next_call_after_regrowth_matches(host, llama, eos, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DECODE_COMPACT_ROWS", "0")
    off = _gen(llama, eos)
    monkeypatch.delenv("UNSLOTH_DECODE_COMPACT_ROWS")
    ids, mask = _ids()
    GG.release(llama)
    llama.__dict__.pop(GG._ATTR, None)
    for _ in range(2):  # the second call reuses the regrown kept cache
        torch.manual_seed(5)
        with torch.inference_mode():
            on = llama.generate(
                input_ids = ids,
                attention_mask = mask,
                max_new_tokens = NEW,
                do_sample = False,
                pad_token_id = 0,
                eos_token_id = eos,
            )
        assert "cache moved" not in GG.stats(llama)["refusals"]
        assert torch.equal(off, on)
    assert GG.kept_cache(llama) is not None


def test_compaction_engages_and_matches_uncompacted(host, llama, eos, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DECODE_COMPACT_ROWS", "0")
    before = R.STATS["compactions"]
    off = _gen(llama, eos)
    assert R.STATS["compactions"] == before
    monkeypatch.delenv("UNSLOTH_DECODE_COMPACT_ROWS")
    growths = len(host.growths)
    on = _gen(llama, eos)
    assert R.STATS["compactions"] > before
    assert torch.equal(off, on)
    # The cache grew during the call (16 -> 32 -> 64 slots) with rows already compacted.
    assert len(host.growths) > growths


def test_cache_grown_while_compacted_is_kept_with_full_rows(host, llama, eos):
    grown = R.STATS["grown while compacted"]
    _gen(llama, eos)
    assert R.STATS["grown while compacted"] > grown
    kept = GG.kept_cache(llama)
    # Kept with new full-batch tensors of its grown size, so the next call reuses it.
    assert kept is not None
    assert all(layer.keys.shape[0] == ROWS for layer in kept.layers)
    assert all(layer.values.shape[0] == ROWS for layer in kept.layers)
    assert KV.enabled()
