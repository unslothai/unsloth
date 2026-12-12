# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import tempfile
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import unsloth  # noqa: F401
from unsloth.utils import ulysses_deepseek as UD


def _spawn(fn, world, *args):
    if "fork" not in mp.get_all_start_methods():
        pytest.skip(
            reason = "ranks are forked so each does not re-import unsloth; no fork on this platform"
        )
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            _entry,
            args = (world, os.path.join(d, "init"), fn, args),
            nprocs = world,
            join = True,
            start_method = "fork",
        )


def _entry(rank, world, init_file, fn, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method = f"file://{init_file}", rank = rank, world_size = world)
    try:
        fn(rank, world, *args)
    finally:
        dist.destroy_process_group()


def _record_all_gather(sent):
    original = dist.all_gather

    def all_gather(tensor_list, tensor, *args, **kwargs):
        sent.append(tensor.numel() * tensor.element_size())
        return original(tensor_list, tensor, *args, **kwargs)

    dist.all_gather = all_gather
    return original


class _Indexer(torch.nn.Module):
    def __init__(self, hidden, q_dim, topk):
        super().__init__()
        self.n_heads, self.head_dim, self.qk_rope_head_dim = 2, 8, 4
        self.index_topk = topk
        self.softmax_scale = self.head_dim**-0.5
        self.wq_b = torch.nn.Linear(q_dim, self.n_heads * self.head_dim)
        self.wk = torch.nn.Linear(hidden, self.head_dim)
        self.k_norm = torch.nn.LayerNorm(self.head_dim)
        self.weights_proj = torch.nn.Linear(hidden, self.n_heads)


def _indexer_worker(rank, world):
    torch.manual_seed(0)
    batch, local_seq, hidden, q_dim, topk = 2, 12, 16, 8, 8
    indexer = _Indexer(hidden, q_dim, topk)
    full_h = torch.randn(batch, local_seq * world, hidden)
    full_q = torch.randn(batch, local_seq * world, q_dim)
    sl = slice(rank * local_seq, (rank + 1) * local_seq)
    module = types.SimpleNamespace(
        apply_rotary_pos_emb = lambda q, k, cos, sin, unsqueeze_dim: (q, k)
    )
    args = (indexer, full_h[:, sl], full_q[:, sl], (None, None), None, module)

    sent = []
    original = _record_all_gather(sent)
    try:
        short = UD._v32_global_topk(*args)
        short_bytes = sent[-1]
        limit = getattr(UD, "_SHORT_POSITIONS_MAX", None)
        UD._SHORT_POSITIONS_MAX = 0
        try:
            wide = UD._v32_global_topk(*args)
        finally:
            UD._SHORT_POSITIONS_MAX = limit
        wide_bytes = sent[-1]
    finally:
        dist.all_gather = original

    # Short positions stay uint16 (half of int32) for attention; the values are the int32 path's.
    assert short.dtype == torch.uint16 and wide.dtype == torch.int32
    assert short.shape == (batch, local_seq * world, topk)
    assert torch.equal(short.to(torch.int32), wide)
    assert wide_bytes == batch * local_seq * topk * 4
    assert short_bytes * 2 == wide_bytes, (short_bytes, wide_bytes)


def _boundary_worker(rank, world):
    full_seq = 1 << 16
    assert UD._position_dtype(full_seq) == torch.int16
    assert UD._position_dtype(full_seq + 1) == torch.int32
    gen = torch.Generator().manual_seed(rank)
    local = torch.randperm(full_seq, generator = gen).view(1, 64, 1024)
    want = torch.cat(
        [
            torch.randperm(full_seq, generator = torch.Generator().manual_seed(r)).view(1, 64, 1024)
            for r in range(world)
        ],
        dim = 1,
    ).to(torch.int32)
    sent = []
    original = _record_all_gather(sent)
    try:
        got = UD._all_gather_positions(local.to(torch.int16), None)
        wide = UD._all_gather_positions(local.to(torch.int32), None)
    finally:
        dist.all_gather = original
    assert got.dtype == torch.uint16 and wide.dtype == torch.int32
    got = got.to(torch.int32)
    assert torch.equal(got, want) and torch.equal(wide, want)
    assert got.max().item() == full_seq - 1 and got.min().item() == 0
    assert sent == [full_seq * 2, full_seq * 4]


def test_v32_indexer_gathers_short_positions_unchanged():
    _spawn(_indexer_worker, 2)


def test_short_positions_round_trip_every_value():
    _spawn(_boundary_worker, 2)


def _attention_inputs(
    seq,
    topk,
    dtype = torch.float64,
):
    torch.manual_seed(0)
    batch, heads, dk, dv = 2, 3, 6, 4
    q = torch.randn(batch, heads, seq, dk, dtype = dtype)
    k = torch.randn(batch, heads, seq, dk, dtype = dtype)
    v = torch.randn(batch, heads, seq, dv, dtype = dtype)
    # Causal picks plus future fill-ins as the indexer gives them for short rows, some past 32767 (the top bit
    # of int16): uint16 must widen them unsigned.
    positions = torch.randint(0, seq, (batch, seq, topk), dtype = torch.int32)
    positions[..., 0] = torch.arange(seq, dtype = torch.int32)  # every row keeps a visible key
    positions[:, :, -1] = 40000 + torch.arange(seq, dtype = torch.int32)
    return q, k, v, positions


def test_compact_positions_match_int32_through_chunked_attention(monkeypatch):
    monkeypatch.setenv("UNSLOTH_CP_ATTN_CHUNK", "5")
    seq, topk = 23, 4
    q, k, v, positions = _attention_inputs(seq, topk)
    grad = torch.randn(2, seq, 3, 4, dtype = torch.float64)
    results, saved = {}, {}
    for name, index in (
        ("int32", positions),
        ("uint16", positions.to(torch.int16).view(torch.uint16)),
    ):
        leaves = [t.clone().requires_grad_(True) for t in (q, k, v)]
        sizes = []

        def pack(t, sizes = sizes):
            if not t.is_floating_point():
                sizes.append(t.numel() * t.element_size())
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            out = UD._sparse_mla_attention(*leaves, index, 0.5, 0.0, True)
        out.backward(grad)
        results[name] = (out.detach(), *(t.grad for t in leaves))
        saved[name] = sum(sizes)
    for a, b in zip(results["int32"], results["uint16"]):
        assert torch.equal(a, b)
    # The positions held for backward: half the bytes.
    assert saved["uint16"] * 2 == saved["int32"] == 2 * seq * topk * 4, saved


def test_kernel_indices_from_compact_positions():
    seq, topk = 9, 5
    positions = _attention_inputs(seq, topk)[3]
    positions[0, -1, 1] = 65535
    want = torch.where(
        positions.long() <= torch.arange(seq).view(1, -1, 1),
        positions,
        torch.full_like(positions, -1),
    )
    for index in (positions, positions.to(torch.int16).view(torch.uint16)):
        got = UD._kernel_indices(index)
        assert got.dtype == torch.int32 and torch.equal(got, want)
    # The int32 input is left as is (the indices are a copy).
    assert positions[0, -1, 1] == 65535
