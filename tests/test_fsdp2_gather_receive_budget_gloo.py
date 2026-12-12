# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Rebuilding a replicated table from row chunks (native FSDP2 sharded loading) gathers it in slices. The
receive buffers of one slice, every rank's piece together, stay within _GATHER_SLICE_BYTES (at least one row
per rank): sizing the slice per rank held world x the budget next to the full table. Output is exact."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import importlib  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from _rendezvous_port import free_port  # noqa: E402

WORLD = 2
# (rows, cols, dtype, slice budget in bytes)
CASES = [
    (25, 6, torch.float32, 96),
    (25, 6, torch.float32, 1),  # below one row per rank: one row per rank
    (7, 3, torch.bfloat16, 4096),
    (1, 5, torch.float32, 64),  # fewer rows than ranks
    (0, 4, torch.float32, 64),
    (33, 8, "float8_e4m3fn", 40),  # byte-gathered dtype
    (40, 16, torch.float32, 1 << 20),  # one slice
]


def _worker(rank, port, results):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = WORLD)
    try:
        _load_native()
        load = importlib.import_module("unsloth.models.fsdp2_load")
        mesh = init_device_mesh("cpu", (WORLD,))
        received = []
        real = dist.all_gather

        def spy(
            outputs,
            tensor,
            group = None,
            **kw,
        ):
            received.append(sum(t.numel() * t.element_size() for t in outputs))
            return real(outputs, tensor, group = group, **kw)

        dist.all_gather = spy
        out = []
        for rows, cols, dtype, budget in CASES:
            if isinstance(dtype, str):
                if not hasattr(torch, dtype):
                    continue
                dtype = getattr(torch, dtype)
            load._GATHER_SLICE_BYTES = budget
            g = torch.Generator().manual_seed(rows * 31 + cols)
            full = torch.randn(rows, cols, generator = g).to(dtype)
            size = -(-rows // WORLD)
            chunk = full[rank * size : (rank + 1) * size].clone()
            info = {"shape": (rows, cols), "world": WORLD, "rank": rank, "packed": False}
            received.clear()
            got = load._full_from_chunks([chunk], info, mesh, dtype, None)
            del chunk
            row_bytes = max(1, cols * full.element_size())
            limit = max(budget, WORLD * row_bytes)
            out.append(
                (
                    str(dtype),
                    budget,
                    got.dtype == dtype
                    and got.shape == full.shape
                    and torch.equal(got.view(torch.uint8), full.view(torch.uint8)),
                    max(received or [0]),
                    limit,
                )
            )
        dist.all_gather = real
        results[rank] = out
    finally:
        dist.destroy_process_group()


def test_slice_receive_stays_in_budget_and_exact():
    ctx = multiprocessing.get_context("spawn")
    manager = ctx.Manager()
    results = manager.dict()
    port = free_port()
    procs = [ctx.Process(target = _worker, args = (r, port, results)) for r in range(WORLD)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(300)
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    for rank in range(WORLD):
        for dtype, budget, exact, peak, limit in results[rank]:
            assert exact, (rank, dtype, budget)
            assert peak <= limit, (rank, dtype, budget, peak, limit)
