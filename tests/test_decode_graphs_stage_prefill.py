# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A warm graph generate writes each layer's prefill KV into the resident decode buffer; CPU only."""

import importlib.util
from pathlib import Path

import pytest
import torch

_SOURCE = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_decode_graphs.py"


@pytest.fixture
def G():
    spec = importlib.util.spec_from_file_location("_unsloth_decode_graphs_stage", _SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PREALLOC = False
    module.MAX_LEN_HINT = 0
    return module


class _Attn(torch.nn.Module):
    pass


def _warm(
    G,
    bsz,
    heads,
    width,
    rows,
    dtype = torch.float16,
):
    attn = _Attn()
    paged = torch.zeros((rows, 2, bsz, heads, width), dtype = dtype)
    attn._unsloth_graph_buffers = {(bsz, dtype, paged.device): (paged,)}
    return attn, paged


def _kv(
    bsz,
    heads,
    length,
    width,
    dtype = torch.float16,
):
    g = torch.Generator().manual_seed(0)
    k = torch.randn((bsz, heads, length, width), generator = g).to(dtype)
    v = torch.randn((bsz, heads, length, width), generator = g).to(dtype)
    return k, v


def test_warm_prefill_writes_into_resident_buffer(G):
    bsz, heads, length, width = 2, 4, 37, 8
    attn, paged = _warm(
        G, bsz, heads, width, rows = G._round_up(length + G.KV_CACHE_INCREMENT + 1, G.BUCKET)
    )
    k, v = _kv(bsz, heads, length, width)
    with G.plan_scope("graph", stage_prefill = True):
        sk, sv = G._stage_prefill_kv(attn, (k, v))
    assert sk.untyped_storage().data_ptr() == paged.untyped_storage().data_ptr()
    assert sv.untyped_storage().data_ptr() == paged.untyped_storage().data_ptr()
    assert torch.equal(sk, k) and torch.equal(sv, v)
    assert torch.equal(paged[:length, 0].permute(1, 2, 0, 3), k)
    assert torch.equal(paged[:length, 1].permute(1, 2, 0, 3), v)
    # The scope restores the previous state.
    assert G._stage_prefill_kv(attn, (k, v))[0] is k


@pytest.mark.parametrize("case", ["no_scope", "small", "batch", "dtype", "cold"])
def test_other_cases_keep_the_prefill_pair(G, case):
    bsz, heads, length, width = 2, 4, 37, 8
    rows = G._round_up(length + G.KV_CACHE_INCREMENT + 1, G.BUCKET)
    if case == "small":
        rows = G._round_up(length, G.BUCKET)
    attn, paged = _warm(G, 1 if case == "batch" else bsz, heads, width, rows)
    if case == "cold":
        del attn._unsloth_graph_buffers
    kv = _kv(bsz, heads, length, width, torch.float32 if case == "dtype" else torch.float16)
    scope = G.plan_scope("graph", stage_prefill = case != "no_scope")
    with scope:
        out = G._stage_prefill_kv(attn, kv)
    assert out is kv
    assert not paged.any()
