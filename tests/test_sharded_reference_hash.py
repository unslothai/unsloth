# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL DPO / KTO key the precomputed reference log-probs cache with hash_module, which calls numpy() and so
raised on the DTensors of tensor parallel and native FSDP2 models before step 1. Unsloth hashes each rank's local
shards instead: the key must match on every rank, change when any rank's shard changes, and stay TRL's own hash
for unsharded models."""

import hashlib
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import unsloth.models.rl as rl


# trl 1.20.0 trainer/utils.py hash_module, verbatim.
def _trl_hash_module(module):
    h = hashlib.sha256()
    for _, tensor in sorted(module.state_dict().items()):
        tensor = tensor.cpu()
        h.update(str(tensor.dtype).encode())
        if tensor.dtype in [torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2]:
            tensor = tensor.to(torch.float32)
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def test_unsharded_model_keeps_trl_hash():
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        module = torch.nn.Linear(8, 4, dtype = dtype)
        assert rl._sharded_reference_hash(_trl_hash_module, module) == _trl_hash_module(module)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, queue):
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = world)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import Shard, distribute_tensor

        mesh = init_device_mesh("cpu", (world,))
        torch.manual_seed(0)
        module = torch.nn.Linear(8, 4, bias = False)
        weight = distribute_tensor(module.weight.detach().clone(), mesh, [Shard(0)])
        module.weight = torch.nn.Parameter(weight, requires_grad = False)
        module.__dict__["_unsloth_tp"] = True

        try:
            _trl_hash_module(module)
            raised = False
        except RuntimeError:
            raised = True

        first = rl._sharded_reference_hash(_trl_hash_module, module)
        again = rl._sharded_reference_hash(_trl_hash_module, module)
        with torch.no_grad():
            if rank == 1:
                module.weight.to_local().add_(1.0)
        changed = rl._sharded_reference_hash(_trl_hash_module, module)
        queue.put((rank, raised, first, again, changed))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason = "torch.distributed unavailable")
def test_sharded_hash_matches_across_ranks_and_sees_remote_shards():
    world = 2
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    mp.start_processes(
        _worker, args = (world, _free_port(), queue), nprocs = world, join = True, start_method = "spawn"
    )
    results = sorted(queue.get(timeout = 60) for _ in range(world))
    for _, raised, first, again, changed in results:
        assert raised, "TRL's hash_module is expected to fail on DTensors"
        assert len(first) == 64 and first == again
        assert changed != first
    assert len({r[2] for r in results}) == 1
    assert len({r[4] for r in results}) == 1
