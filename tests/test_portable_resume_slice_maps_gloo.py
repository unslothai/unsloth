# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Portable resume slice maps (2 gloo CPU ranks): contiguous shards keep their positions as runs, not int64
vectors of 16 bytes per local element, and every rank still loads exactly its part of each 1-GPU moment
(tensor parallel even / uneven / column / fused parts, padded expert parallel stacks, a scattered column map that
keeps vectors, a run map past the slice-by-slice limit, and a trainable without saved state)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

WORLD = 2


def _model(epn, mesh, rank):
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    g = torch.Generator().manual_seed(0)
    m = torch.nn.Module()
    fulls = {}

    def add(name, p, full):
        m.register_parameter(name, p)
        fulls[name] = full

    for name, shape, dim in (
        ("rows", (64, 64), 0),  # one run
        ("uneven", (63, 10), 0),
        ("cols", (16, 40), 1),  # one run per row
        ("many_cols", (600, 4), 1),  # 600 runs: past the slice-by-slice limit
        ("scattered", (12, 2), 1),  # runs of 1: keeps the index vectors
    ):
        full = torch.randn(shape, generator = g)
        add(name, torch.nn.Parameter(distribute_tensor(full, mesh, [Shard(dim)])), full)
    parts = (32, 16)  # fused parts: each rank holds its slice of every part
    full = torch.randn(sum(parts), 6, generator = g)
    pieces, start = [], 0
    for size in parts:
        step = size // WORLD
        pieces.append(full[start + rank * step : start + (rank + 1) * step])
        start += size
    p = torch.nn.Parameter(
        DTensor.from_local(
            torch.cat(pieces),
            mesh,
            [Shard(0)],
            run_check = False,
            shape = full.shape,
            stride = full.stride(),
        )
    )
    p._unsloth_tp_parts = (0, parts)
    add("fused", p, full)
    m.__dict__[epn._EP] = mesh
    for name, groups, per, E, E_pad, k in (("experts", 1, 5, 3, 4, 7), ("gate_up", 2, 3, 3, 4, 5)):
        full = torch.randn(groups * E * per, k, generator = g)
        padded = torch.zeros(groups, E_pad, per, k)
        padded[:, :E] = full.reshape(groups, E, per, k)
        per_rank = E_pad // WORLD
        p = torch.nn.Parameter(
            padded[:, rank * per_rank : (rank + 1) * per_rank].reshape(-1, k).clone()
        )
        setattr(p, epn._EP, (0, groups, per, E, E_pad, WORLD))
        add(name, p, full)
    full = torch.randn(9, 4, generator = g)
    add("whole", torch.nn.Parameter(full.clone()), full)
    add("no_state", torch.nn.Parameter(torch.zeros(4, 4)), None)
    return m, fulls


def _case(rank):
    from torch.distributed.device_mesh import DeviceMesh
    from unsloth_models_loader import load_models_module

    pr = load_models_module("portable_resume")
    epn = load_models_module("ep_native")
    mesh = DeviceMesh("cpu", list(range(WORLD)), mesh_dim_names = ("tp",))
    m, fulls = _model(epn, mesh, rank)
    g = torch.Generator().manual_seed(1)
    named = {
        "state": {},
        "param_groups": [
            {
                "lr": 1e-3,
                "betas": (0.9, 0.999),
                "eps": 1e-8,
                "weight_decay": 0.0,
                "amsgrad": False,
                "params": list(fulls),
            }
        ],
    }
    for n, full in fulls.items():
        if full is not None:
            named["state"][n] = {
                "step": torch.tensor(3.0),
                "exp_avg": torch.randn(full.shape, generator = g),
                "exp_avg_sq": torch.rand(full.shape, generator = g),
            }
    maps = pr._slice_maps(m)
    map_bytes = {
        n: sum(t.nbytes for t in v if torch.is_tensor(t)) for n, v in maps.items() if v is not None
    }
    opt = torch.optim.AdamW(m.parameters(), lr = 1e-3)
    pr.portable_load_optimizer(m, opt, named)
    params = dict(m.named_parameters())
    exact = {}
    for n, full in fulls.items():
        state = opt.state.get(params[n], {})
        if full is None:
            exact[n] = "exp_avg" not in state
            continue
        exact[n] = all(
            torch.equal(pr._full_value(m, params[n], state[key]).cpu(), named["state"][n][key])
            for key in ("exp_avg", "exp_avg_sq")
        )
    pad_zero = True
    if rank == 1:  # rank 1 holds expert 2 and the zero pad expert 3
        for n, groups, per in (("experts", 1, 5), ("gate_up", 2, 3)):
            v = opt.state[params[n]]["exp_avg"]
            pad_zero &= bool((v.reshape(groups, 2, per, -1)[:, 1] == 0).all())
    local = {
        n: params[n].to_local().numel() if hasattr(params[n], "to_local") else params[n].numel()
        for n in map_bytes
    }
    return {"map_bytes": map_bytes, "local": local, "exact": exact, "pad_zero": pad_zero}


def _worker(rank, tmp):
    import datetime

    import torch.distributed as dist

    os.environ.update(RANK = str(rank), WORLD_SIZE = str(WORLD), LOCAL_RANK = str(rank))
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), WORLD),
        rank = rank,
        world_size = WORLD,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = _case(rank)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}" + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def test_slice_maps_store_runs_and_load_each_rank_part_exactly():
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(reason = "torch build has no gloo backend; this test needs 2 gloo CPU ranks")
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, tmp)) for r in range(WORLD)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
        for p in procs:
            p.join(max(1, deadline - time.monotonic()))
            if p.is_alive():
                p.terminate()
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            if os.path.exists(os.path.join(tmp, f"result_{r}.pt"))
            else None
            for r in range(WORLD)
        ]
    for rank, res in enumerate(results):
        assert res is not None and "error" not in res, (rank, res)
        assert all(res["exact"].values()), (rank, res["exact"])
        assert res["pad_zero"], rank
        sizes = res["map_bytes"]
        # Contiguous shards: 24 bytes per run, not 16 per local element.
        for n in ("rows", "uneven", "fused", "experts"):
            assert sizes[n] <= 24 * 2, (rank, n, sizes[n], res["local"][n])
        assert sizes["gate_up"] <= 24 * 2, (rank, sizes["gate_up"])
        assert sizes["cols"] <= 24 * 16, (rank, sizes["cols"])
        assert sizes["many_cols"] <= 24 * 600, (rank, sizes["many_cols"])
        # A scattered map is no smaller as runs: it keeps the vectors.
        assert sizes["scattered"] == 16 * res["local"]["scattered"], (rank, sizes["scattered"])
