# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Expert parallel gathers of one-byte float experts (block FP8 weights, e8m0 scales) on gloo: the fused stack
gather (_gather_expert, all_gather and gather-to-rank) and the per-expert list gather (gather_list_state) send
them as uint8. Before, the float8 tensors went into the collective as they are and gloo raised "Invalid scalar
type"; the result must be the 1-GPU tensors, bitwise."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))
from unsloth_models_loader import load_models_module  # noqa: E402

_DTYPES = [n for n in ("float8_e4m3fn", "float8_e5m2", "float8_e8m0fnu") if hasattr(torch, n)]
E, EP, ROWS, COLS = 4, 2, 3, 5


def _expert(e, dtype):
    # Bit patterns per expert (any byte, NaN codes included), compared bitwise.
    g = torch.Generator().manual_seed(100 + e)
    return torch.randint(0, 256, (ROWS, COLS), generator = g, dtype = torch.uint8).view(dtype)


def _case(rank, dtype_name):
    import torch.nn as nn
    import torch.distributed as dist

    epn = load_models_module("ep_native")
    lists = load_models_module("ep_expert_lists")
    dtype = getattr(torch, dtype_name)
    per_rank = E // EP
    want = torch.stack([_expert(e, dtype) for e in range(E)])
    out = {"module": epn.__file__}
    try:
        local = nn.Parameter(
            want[rank * per_rank : (rank + 1) * per_rank].clone(), requires_grad = False
        )
        setattr(local, epn._EP, (0, 1, 1, E, E, EP))  # dim, groups, per, E, E_pad, ep
        full = epn._gather_expert(local, None)
        to0 = epn._gather_expert(local, None, dst = 0)
        out["stack"] = torch.equal(full.view(torch.uint8), want.view(torch.uint8))
        out["stack_dst"] = (
            (to0 is None) if rank else torch.equal(to0.view(torch.uint8), want.view(torch.uint8))
        )
    except Exception as exc:
        out["stack_error"] = f"{type(exc).__name__}: {exc}"

    class _Expert(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.weight = nn.Parameter(w, requires_grad = False)

    try:
        lst = nn.ModuleList([_Expert(_expert(e, dtype)) for e in range(E)])
        lst.__dict__["_template"] = _Expert(torch.empty(ROWS, COLS, dtype = dtype, device = "meta"))
        model = nn.Module()
        model.experts = lst
        shard = types.SimpleNamespace(
            per_rank = per_rank,
            lo = rank * per_rank,
            hi = (rank + 1) * per_rank,
            ep = EP,
            experts = E,
            uniform_buffers = True,
        )
        lists._containers = lambda m: [(model, shard, lst)]
        state = lists.gather_list_state(model, None)
        out["list"] = sorted(state) == sorted(f"experts.{e}.weight" for e in range(E)) and all(
            torch.equal(
                state[f"experts.{e}.weight"].view(torch.uint8), _expert(e, dtype).view(torch.uint8)
            )
            for e in range(E)
        )
    except Exception as exc:
        out["list_error"] = f"{type(exc).__name__}: {exc}"
    dist.barrier()
    return out


def _worker(rank, port, tmp, dtype_name):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port), RANK = str(rank), WORLD_SIZE = str(EP)
    )
    import datetime

    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = EP, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        res = _case(rank, dtype_name)
        torch.save(res, os.path.join(tmp, f"r{rank}.pt"))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype_name", _DTYPES)
def test_ep_gathers_one_byte_float_experts_bitwise(dtype_name):
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        port = free_port()
        procs = [ctx.Process(target = _worker, args = (r, port, tmp, dtype_name)) for r in range(EP)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(300)
        assert [p.exitcode for p in procs] == [0] * EP
        results = [torch.load(os.path.join(tmp, f"r{r}.pt"), weights_only = False) for r in range(EP)]
    print("EP_FLOAT8", dtype_name, results)
    for r in results:
        assert "stack_error" not in r and "list_error" not in r, r
        assert r["stack"] and r["stack_dst"] and r["list"], r
