# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Portable resume slice maps for evenly sharded tp parameters (plain Shard(d) and fused QKV / gate_up parts)
come from the global shape: no full float64 id tensor is gathered, and the maps and restored Adam moments
equal the id-gather path's exactly."""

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

# name, global shape, shard dim, fused parts along that dim (None: plain), direct map expected
CASES = (
    ("qkv", (48, 16), 0, (32, 8, 8), True),
    ("gate_up", (40, 8), 0, (20, 20), True),
    ("qkv_bias", (48,), 0, (32, 8, 8), True),
    ("rows", (64, 12), 0, None, True),
    ("cols", (10, 24), 1, None, True),
    ("fused_cols", (6, 24), 1, (16, 8), True),
    ("three_d", (3, 8, 5), 1, (4, 4), True),
    ("thin", (2, 1), 0, None, True),
    ("uneven", (63, 10), 0, None, False),
    ("uneven_cols", (4, 9), 1, None, False),
)


def _model(mesh, rank):
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor

    g = torch.Generator().manual_seed(0)
    m = torch.nn.Module()
    fulls = {}
    for name, shape, dim, parts, _ in CASES:
        full = torch.randn(shape, generator = g)
        if parts is None or any(n % WORLD for n in parts):
            p = torch.nn.Parameter(distribute_tensor(full, mesh, [Shard(dim)]))
        else:
            pieces, start = [], 0
            for size in parts:
                step = size // WORLD
                pieces.append(full.narrow(dim, start + rank * step, step))
                start += size
            p = torch.nn.Parameter(
                DTensor.from_local(
                    torch.cat(pieces, dim = dim).contiguous(),
                    mesh,
                    [Shard(dim)],
                    run_check = False,
                    shape = full.shape,
                    stride = full.stride(),
                )
            )
            p._unsloth_tp_parts = (dim, parts)
        m.register_parameter(name, p)
        fulls[name] = full
    return m, fulls


def _same(a, b):
    if a is None or b is None:
        return a is b
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if torch.is_tensor(x) or torch.is_tensor(y):
            if not (
                torch.is_tensor(x)
                and torch.is_tensor(y)
                and x.dtype == y.dtype
                and torch.equal(x, y)
            ):
                return False
        elif x != y:
            return False
    return True


def _case(rank):
    from torch.distributed.device_mesh import DeviceMesh
    from unsloth_models_loader import load_models_module

    pr = load_models_module("portable_resume")
    mesh = DeviceMesh("cpu", list(range(WORLD)), mesh_dim_names = ("tp",))
    m, fulls = _model(mesh, rank)
    params = dict(m.named_parameters())

    gathered = []
    real_full_value = pr._full_value

    def counting(model, p, value, *a, **k):
        gathered.append(next(n for n, q in params.items() if q is p))
        return real_full_value(model, p, value, *a, **k)

    pr._full_value = counting
    try:
        maps = pr._slice_maps(m)
    finally:
        pr._full_value = real_full_value

    # The id-gather maps, for every parameter, with the direct route switched off.
    real_direct = getattr(pr, "_shard_runs", None)
    if real_direct is not None:
        pr._shard_runs = lambda *a, **k: None
    try:
        reference = pr._slice_maps(m)
    finally:
        if real_direct is not None:
            pr._shard_runs = real_direct
    same = {n: _same(maps[n], reference[n]) for n in maps}

    g = torch.Generator().manual_seed(1)
    named = {
        "state": {
            n: {
                "step": torch.tensor(3.0),
                "exp_avg": torch.randn(full.shape, generator = g),
                "exp_avg_sq": torch.rand(full.shape, generator = g),
            }
            for n, full in fulls.items()
        },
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
    opt = torch.optim.AdamW(m.parameters(), lr = 1e-3)
    pr.portable_load_optimizer(m, opt, named)
    exact = {
        n: all(
            torch.equal(
                pr._full_value(m, params[n], opt.state[params[n]][key]).cpu(),
                named["state"][n][key],
            )
            for key in ("exp_avg", "exp_avg_sq")
        )
        for n in fulls
    }
    return {"gathered": gathered, "same": same, "exact": exact}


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


@pytest.fixture(scope = "module")
def results():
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
        out = []
        for r in range(WORLD):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
    for rank, res in enumerate(out):
        assert res is not None and "error" not in res, (rank, res)
    return out


def test_even_tp_shards_map_without_gathering_ids(results):
    direct = {name for name, *_, ok in CASES if ok}
    for rank, res in enumerate(results):
        assert not direct & set(res["gathered"]), (rank, res["gathered"])
        assert set(res["gathered"]) == {name for name, *_, ok in CASES if not ok}, (
            rank,
            res["gathered"],
        )


def test_direct_maps_equal_id_gather_and_restore_exactly(results):
    for rank, res in enumerate(results):
        assert all(res["same"].values()), (rank, res["same"])
        assert all(res["exact"].values()), (rank, res["exact"])
