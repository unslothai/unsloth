# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The restored causal BlockMask (softcap / sinks / head_dim > 256 flex calls) is built from tile coordinates;
it must match create_block_mask(q_idx >= kv_idx) tensor for tensor, and give the same flex outputs and grads."""

from pathlib import Path

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

import unsloth.models._utils as U

# This tree's helper, not an installed unsloth.
assert Path(U.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])

_FIELDS = (
    "kv_num_blocks",
    "kv_indices",
    "full_kv_num_blocks",
    "full_kv_indices",
    "q_num_blocks",
    "q_indices",
    "full_q_num_blocks",
    "full_q_indices",
)
# Around tile edges (127 / 128 / 129), one tile, many tiles, and ragged tails.
_Q_LENS = (1, 2, 63, 127, 128, 129, 255, 256, 257, 300, 384, 511, 640, 1000, 1025, 2049)
_KV_LENS = (1, 7, 127, 128, 129, 200, 256, 257, 383, 512, 777, 1024, 1153, 1500, 2048)


def _reference(q_len, kv_len):
    return create_block_mask(lambda b, h, q, kv: q >= kv, None, None, q_len, kv_len, device = "cpu")


def _assert_same(direct, reference):
    assert direct.seq_lengths == reference.seq_lengths
    assert direct.BLOCK_SIZE == reference.BLOCK_SIZE
    for name in _FIELDS:
        a, b = getattr(direct, name), getattr(reference, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride(), name
            assert torch.equal(a, b), name


@pytest.mark.parametrize("q_len", _Q_LENS)
@pytest.mark.parametrize("kv_len", _KV_LENS)
def test_tile_built_mask_matches_create_block_mask(q_len, kv_len):
    _assert_same(
        U._causal_block_mask_from_tiles(q_len, kv_len, torch.device("cpu")),
        _reference(q_len, kv_len),
    )


def test_cache_entry_is_the_tile_built_mask():
    U._CAUSAL_BLOCK_MASKS.clear()
    q = torch.empty(1, 1, 300, 8)
    mask = U._causal_block_mask(q, q)
    assert U._causal_block_mask(q, q) is mask
    _assert_same(mask, _reference(300, 300))
    U._CAUSAL_BLOCK_MASKS.clear()


@pytest.mark.parametrize("length", (129, 300, 512))
def test_flex_forward_matches(length):
    # CPU flex has no backward; the CUDA forward / backward check runs on a GPU host.
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, length, 16) for _ in range(3))
    outputs = [
        flex_attention(
            q, k, v, block_mask = mask, score_mod = lambda s, b, h, i, j: torch.tanh(s / 8) * 8
        )
        for mask in (
            U._causal_block_mask_from_tiles(length, length, torch.device("cpu")),
            _reference(length, length),
        )
    ]
    assert torch.equal(outputs[0], outputs[1])


def test_old_torch_keeps_the_compiled_builder(monkeypatch):
    calls = []
    import torch.nn.attention.flex_attention as flex

    def fake_create_block_mask(*args, **kwargs):
        calls.append(kwargs.get("_compile"))
        return "built"

    monkeypatch.setattr(U, "_from_kv_blocks_skips_q_blocks", lambda: False)
    monkeypatch.setattr(flex, "create_block_mask", fake_create_block_mask)
    assert U._build_causal_block_mask(300, 300, torch.device("cpu")) == "built"
    assert calls == [True]
