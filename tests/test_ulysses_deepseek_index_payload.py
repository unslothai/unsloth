# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""DeepSeek-V3.2 Ulysses indexer: top-k positions of a sequence up to 2 ** 16 long are gathered as two bytes each
and come back as the same int32 positions. CPU gloo ranks."""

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
        UD._SHORT_POSITIONS_MAX = 0  # every position as int32, the old payload
        try:
            wide = UD._v32_global_topk(*args)
        finally:
            UD._SHORT_POSITIONS_MAX = limit
        wide_bytes = sent[-1]
    finally:
        dist.all_gather = original

    assert short.dtype == wide.dtype == torch.int32
    assert short.shape == (batch, local_seq * world, topk)
    assert torch.equal(short, wide)
    assert wide_bytes == batch * local_seq * topk * 4
    assert short_bytes * 2 == wide_bytes, (short_bytes, wide_bytes)


def _boundary_worker(rank, world):
    # Every position of a 2 ** 16 sequence on each rank, permuted per rank: bit 15 set for half of them.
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
    assert got.dtype == wide.dtype == torch.int32
    assert torch.equal(got, want) and torch.equal(wide, want)
    assert got.max().item() == full_seq - 1 and got.min().item() == 0
    assert sent == [full_seq * 2, full_seq * 4]


def test_v32_indexer_gathers_short_positions_unchanged():
    _spawn(_indexer_worker, 2)


def test_short_positions_round_trip_every_value():
    _spawn(_boundary_worker, 2)
