# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 sharded loading gathers a replicated table (the frozen lm_head kept whole, Qwen3.8-27B on a
T4) from this rank's chunk. The chunk must leave the GPU before the full table is allocated: holding both
put the sharding peak at 13.9 GiB of a T4's 14.56."""

import os
import sys

import pytest
from real_accelerator import accelerator_device_type, accelerator_module, has_real_cuda_or_xpu
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402

pytestmark = pytest.mark.skipif(not has_real_cuda_or_xpu(), reason = "needs a CUDA or XPU device")

DEVICE = accelerator_device_type()
# Gloo collectives take CUDA tensors but not XPU ones; Intel XPU uses XCCL.
_DEVICE_BACKEND = "gloo" if DEVICE == "cuda" else "xccl"

MIB = 1 << 20


@pytest.fixture(scope = "module")
def mesh():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _rendezvous_port import free_port

    if _DEVICE_BACKEND == "xccl" and not getattr(dist, "is_xccl_available", lambda: False)():
        pytest.skip("needs XCCL on XPU")
    own = not dist.is_initialized()
    if own:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(free_port()))
        dist.init_process_group(f"{DEVICE}:{_DEVICE_BACKEND},cpu:gloo", rank = 0, world_size = 1)
    yield init_device_mesh(DEVICE, (1,))
    if own:
        dist.destroy_process_group()


def _pending(
    rows,
    cols,
    shared = False,
):
    """Head weight as a begin_shard chunk behind a meta placeholder (world 1 holds the whole table)."""
    import importlib

    _load_native()
    load = importlib.import_module("unsloth.models.fsdp2_load")
    torch.manual_seed(0)
    chunk = torch.randn(rows, cols, device = DEVICE).to(torch.float16)
    expect = chunk.clone().cpu()
    model = nn.Module()
    model.head = nn.Linear(cols, rows, bias = False, device = "meta", dtype = torch.float16)
    meta = model.head.weight
    meta.requires_grad_(False)
    meta.__dict__["_unsloth_fsdp2_pending"] = True
    info = {
        "shape": (rows, cols),
        "world": 1,
        "rank": 0,
        "ranks": [0],
        "rows": (0, rows),
        "packed": False,
    }
    pending = {(id(model.head), "weight"): (chunk, info)}
    if shared:
        model.twin = nn.Linear(cols, rows, bias = False, device = "meta", dtype = torch.float16)
        model.twin._parameters["weight"] = meta
        pending[(id(model.twin), "weight")] = (chunk, info)
    del chunk
    return load, model, pending, expect


def test_chunk_leaves_the_gpu_before_the_full_table(mesh, monkeypatch):
    load, model, pending, expect = _pending(4096, 32768)  # 256 MiB float16
    monkeypatch.setattr(load, "_GATHER_SLICE_BYTES", 8 * MIB)
    replicated = {model.head.weight}
    accelerator_module().synchronize()
    start = accelerator_module().memory_allocated()
    accelerator_module().reset_peak_memory_stats()
    done = load.gather_replicated(model, pending, replicated, mesh, device = torch.device(DEVICE))
    accelerator_module().synchronize()
    over = accelerator_module().max_memory_allocated() - start
    assert done == 1 and not pending
    weight = model.head.weight
    assert weight.device.type == DEVICE and weight in replicated
    assert torch.equal(weight.cpu(), expect)  # bytes unchanged
    # Base held chunk + full (256 MiB over the start); now only the gather slices.
    assert over <= 64 * MIB, f"{over / MIB:.0f} MiB over the start"
    assert accelerator_module().memory_allocated() - start <= 1 * MIB


def test_shared_chunk_is_gathered_once_and_exact(mesh, monkeypatch):
    load, model, pending, expect = _pending(512, 4096, shared = True)
    monkeypatch.setattr(load, "_GATHER_SLICE_BYTES", 1 * MIB)
    replicated = {model.head.weight}
    done = load.gather_replicated(model, pending, replicated, mesh, device = torch.device(DEVICE))
    assert done == 1 and not pending
    assert model.head.weight is model.twin.weight
    assert torch.equal(model.head.weight.cpu(), expect)


def test_gather_to_host_frees_the_gpu_chunk_first(mesh, monkeypatch):
    load, model, pending, expect = _pending(4096, 32768)
    monkeypatch.setattr(load, "_GATHER_SLICE_BYTES", 8 * MIB)
    replicated = {model.head.weight}
    accelerator_module().synchronize()
    start = accelerator_module().memory_allocated()
    done = load.gather_replicated(model, pending, replicated, mesh, device = torch.device("cpu"))
    assert done == 1
    assert model.head.weight.device.type == "cpu"
    assert torch.equal(model.head.weight, expect)
    assert start - accelerator_module().memory_allocated() >= 255 * MIB  # the GPU chunk is gone
