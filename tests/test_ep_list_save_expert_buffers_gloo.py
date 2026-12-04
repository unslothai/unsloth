# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A whole-model state dict under expert parallel keeps every rank's per-expert persistent buffers."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))


def _epn():
    from unsloth_models_loader import load_models_module
    return load_models_module("ep_native")


class _Inner(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.register_buffer("step", torch.tensor([scale, scale + 1], dtype = torch.int64))
        self.register_buffer("cache", torch.full((2,), float(scale)), persistent = False)


class _Expert(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((2,), float(scale)))
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.register_buffer("tmp", torch.full((3,), float(scale)), persistent = False)
        self.inner = _Inner(scale)

    def forward(self, x):
        return self.weight * x * self.scale


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = torch.nn.ModuleList([_Expert(s) for s in (1, 3, 5, 7)])
        self.router = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.router * sum(expert(x) for expert in self.experts)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()
        self.register_buffer("shared", torch.tensor(5.0))

    def forward(self, x):
        return self.block(x)


def _case_save(rank, world, tmp):
    from torch.distributed.device_mesh import DeviceMesh

    epn = _epn()
    model = _Model()
    epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    to_dst = epn.ep_full_adapter_state_dict(model, adapter = False, dst = 0)
    to_all = epn.ep_full_adapter_state_dict(model, adapter = False)
    return {"file": epn.__file__, "dst": to_dst, "all": to_all}


class _Ragged(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.register_buffer("scale", torch.ones(n))

    def forward(self, x):
        return self.weight * x


def _case_ragged(rank, world, tmp):
    from torch.distributed.device_mesh import DeviceMesh

    epn = _epn()
    model = _Model()
    model.block.experts = torch.nn.ModuleList([_Ragged(1), _Ragged(2)])
    epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    try:
        epn.ep_full_adapter_state_dict(model, adapter = False, dst = 0)
    except NotImplementedError as exc:
        return {"refused": str(exc)}
    return {"refused": None}


def _worker(rank, world, tmp, case):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        res = globals()[case](rank, world, tmp)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(case, world = 2):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, case)) for r in range(world)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 120
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.2)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


def _same(got, want):
    assert sorted(got) == sorted(want), (sorted(set(want) - set(got)), sorted(set(got) - set(want)))
    for k, v in want.items():
        assert got[k].dtype == v.dtype and got[k].shape == v.shape, (k, got[k], v)
        assert torch.equal(got[k].cpu(), v), (k, got[k], v)


def test_full_state_dict_keeps_every_ranks_expert_buffers():
    results = _spawn("_case_save")
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)
    want = _Model().state_dict()
    assert "block.experts.3.inner.step" in want and "block.experts.3.tmp" not in want
    _same(results[0]["dst"], want)
    assert results[1]["dst"] is None
    for r in results:
        _same(r["all"], want)


def test_full_state_dict_refuses_experts_with_different_buffers():
    results = _spawn("_case_ragged")
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["refused"] and "same persistent buffers" in r["refused"], r
