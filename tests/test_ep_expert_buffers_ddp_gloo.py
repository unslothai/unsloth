# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel per-expert ModuleList experts with buffers (gloo CPU, 2 ranks): DDP's buffer broadcast from rank
0 must not overwrite another rank's expert buffers (each rank holds different global experts under their names)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))


def _epn():
    from unsloth_models_loader import load_models_module
    return load_models_module("ep_native")


class _Expert(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.register_buffer("scale", torch.tensor(float(scale)))

    def forward(self, x):
        return self.weight * x * self.scale


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = torch.nn.ModuleList([_Expert(1), _Expert(3)])
        self.router = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.router * sum(expert(x) for expert in self.experts)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()
        self.register_buffer(
            "shared", torch.tensor(5.0)
        )  # a replicated buffer: DDP still broadcasts it

    def forward(self, x):
        return self.block(x)


def _case_buffers(rank, world, tmp):
    from torch.distributed.device_mesh import DeviceMesh

    epn = _epn()
    ref = _Model()
    x = torch.ones(1, 1, requires_grad = True)
    want = ref(x)
    want.sum().backward()
    want_y, want_dx = float(want), float(x.grad)
    model = _Model()
    epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    if rank:
        model.shared.fill_(7.0)
    wrapped = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers = True)
    ys, dxs = [], []
    for _ in range(2):  # DDP broadcasts the buffers before every forward
        x = torch.ones(1, 1, requires_grad = True)
        y = wrapped(x)
        y.sum().backward()
        ys.append(float(y))
        dxs.append(float(x.grad))
    return {
        "y": ys,
        "dx": dxs,
        "want": (want_y, want_dx),
        "scales": {n: float(b) for n, b in model.named_buffers() if n.startswith("block.experts.")},
        "shared": float(model.shared),
        "file": epn.__file__,
    }


def _worker(rank, world, tmp, case, kwargs):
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
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(
    case,
    world = 2,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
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


def _ok(results):
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:  # each arm imports its own tree
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)


def test_ddp_keeps_each_ranks_expert_buffers():
    results = _spawn("_case_buffers")
    _ok(results)
    assert results[0]["scales"] == {"block.experts.0.scale": 1.0}, results
    assert results[1]["scales"] == {"block.experts.1.scale": 3.0}, results
    for r in results:
        assert r["y"] == [r["want"][0]] * 2 == [4.0] * 2, results
        assert r["dx"] == [r["want"][1]] * 2, results
        assert r["shared"] == 5.0, results  # replicated buffers still follow rank 0
