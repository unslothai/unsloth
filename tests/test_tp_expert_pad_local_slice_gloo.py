# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""gloo CPU: an uneven expert split builds only this rank's padded slice, never the whole zero padded stack.

Every layout _shard_moe_experts shards (expert stacks on dim 0, lora_A rows, rank-major and expert-major lora_B
columns) must give bitwise the shard of the padded stack, the same DTensor metadata and layout tags, and no
tensor as large as the full stack may be allocated while sharding."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import socket  # noqa: E402
from datetime import timedelta  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402
import torch.nn as nn  # noqa: E402

# (dim, groups, per) as _shard_moe_experts passes them: stack, lora_A, rank-major lora_B, expert-major lora_B.
LAYOUTS = ((0, 1, 1), (0, 1, 3), (1, 3, 1), (1, 1, 3))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _storage(t):
    """The data pointer of a plain (or Parameter), non-meta tensor's storage, else None."""
    if type(t) not in (torch.Tensor, nn.Parameter) or t.is_meta:
        return None
    try:
        return t.untyped_storage().data_ptr()
    except RuntimeError:
        return None


def _largest_allocation(fn):
    from torch.utils._python_dispatch import TorchDispatchMode

    largest = [0]

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            inputs = {_storage(a) for a in torch.utils._pytree.tree_leaves((args, kwargs))}
            for t in out if isinstance(out, (tuple, list)) else (out,):
                # New CPU storage only: views (detach, narrow, unflatten) and meta stride probes allocate nothing.
                if _storage(t) is not None and _storage(t) not in inputs:
                    largest[0] = max(largest[0], t.untyped_storage().nbytes() // t.element_size())
            return out

    with Record():
        result = fn()
    return result, largest[0]


def _worker(rank, world, port, cases, queue):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_tp_native_oracle import REPO, tpn

    assert os.path.dirname(os.path.abspath(tpn.__file__)) == os.path.join(REPO, "unsloth", "models")

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=timedelta(seconds=60))
    try:
        mesh = DeviceMesh("cpu", list(range(world)))
        checked = 0
        for E, dtype in cases:
            per_rank = max(2, -(-E // world))
            E_pad = per_rank * world
            for dim, groups, per in LAYOUTS:
                n = E * groups * per
                size = (n, 4, 6) if (dim, per) == (0, 1) else (n, 5) if dim == 0 else (5, n)
                g = torch.Generator().manual_seed(1000 * E + 10 * dim + per)
                full = torch.randn(size, generator=g).to(dtype)
                if dim == 1:
                    full = full.t().contiguous().t()  # a column view: not contiguous on dim 1
                requires_grad = bool(checked % 2)
                owner = nn.Module()
                owner.weight = nn.Parameter(full, requires_grad=requires_grad)

                param, largest = _largest_allocation(
                    lambda: tpn._shard_expert_param(
                        owner, "weight", dim, groups, per, E, E_pad, mesh, rank, world
                    )
                )
                view = full.unflatten(dim, (groups, E, per))
                zeros = view.new_zeros(view.shape[: dim + 1] + (E_pad - E,) + view.shape[dim + 2 :])
                padded = torch.cat([view, zeros], dim=dim + 1).flatten(dim, dim + 2)
                parts = (E_pad * per,) * groups
                want = tpn.shard_slice(padded, dim, parts, rank, world)

                assert owner._parameters["weight"] is param
                local = param.to_local()
                assert local.dtype == dtype and local.is_contiguous()
                assert torch.equal(local, want), (E, dim, groups, per)
                assert tuple(param.shape) == tuple(padded.shape)
                assert param.stride() == padded.stride()
                assert param.requires_grad == requires_grad
                assert [type(p).__name__ for p in param.placements] == ["Shard"]
                assert param.placements[0].dim == dim
                pad = (groups, E, E_pad, per)
                assert param._unsloth_tp_parts == (dim, parts, pad)
                assert owner._unsloth_tp_layouts["weight"] == (dim, parts, world, pad)
                assert (
                    largest < full.numel()
                ), f"sharding allocated {largest} elements, the full stack has {full.numel()}"
                # The whole padded stack regathers bitwise and trims back to the input.
                regathered = tpn._unpermute(param.full_tensor(), dim, parts, world)
                assert torch.equal(regathered, padded)
                assert torch.equal(
                    tpn._trim_expert_pad(regathered, dim, groups, E, E_pad, per), full
                )
                if requires_grad:
                    local.float().sum().backward()
                    assert torch.equal(param.grad.to_local(), torch.ones_like(local))
                checked += 1
        queue.put((rank, checked))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world,cases",
    [
        (2, [(3, torch.float32), (5, torch.bfloat16), (7, torch.float16)]),
        (3, [(4, torch.bfloat16), (5, torch.float32), (7, torch.float32)]),
    ],
    ids=["tp2_e3_e5_e7", "tp3_e4_padding_rank_e5_e7"],
)
def test_uneven_expert_split_builds_only_the_local_slice(world, cases):
    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    mp.start_processes(
        _worker,
        args=(world, _free_port(), cases, queue),
        nprocs=world,
        join=True,
        start_method="spawn",
    )
    done = sorted(queue.get() for _ in range(world))
    assert done == [(r, len(cases) * len(LAYOUTS)) for r in range(world)], done
