# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel with replicas (ep < world): every replica of an expert must start from one adapter.

get_peft_model seeds the LoRA init only when random_state is given, so ranks can draw different adapters.
DDP's start broadcast skips the expert parameters (rank-local) and ep_sync_expert_grads only sums their
gradients, so replicas that started apart stayed apart for the whole run."""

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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))


def _epn():
    from unsloth_models_loader import load_models_module
    return load_models_module("ep_native")


class _Expert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(3))
        self.lora_A = torch.nn.Parameter(
            torch.ones(3), requires_grad = False
        )  # another adapter's, frozen

    def forward(self, x):
        return (self.weight + self.lora_A) * x


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = torch.nn.ModuleList([_Expert(), _Expert()])
        self.router = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.router * sum(expert(x) for expert in self.experts)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()

    def forward(self, x):
        return self.block(x)


def _case_replicas(rank, world, tmp):
    from torch.distributed.device_mesh import init_device_mesh

    epn = _epn()
    model = _Model()
    with torch.no_grad():
        for i, expert in enumerate(model.block.experts):
            expert.weight.fill_(10 * rank + i)  # each rank drew its own init
            expert.lora_A.fill_(100 * rank + i)
    mesh = init_device_mesh("cpu", (world // 2, 2), mesh_dim_names = ("ep_rep", "ep"))
    epn.apply_expert_parallel(model, mesh)
    return {
        "params": {
            n: p.detach().clone()
            for n, p in model.named_parameters()
            if n.startswith("block.experts.")
        },
        "ep_rank": mesh["ep"].get_local_rank(),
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
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(case, world, **kwargs):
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


def test_expert_replicas_start_from_the_first_replicas_adapter():
    results = _spawn("_case_replicas", world = 4)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)
    # ep innermost: ranks 0 and 2 hold expert 0, ranks 1 and 3 expert 1; replica 0 (ranks 0, 1) is the source.
    for rank, src in ((2, 0), (3, 1)):
        mine, first = results[rank], results[src]
        assert mine["ep_rank"] == first["ep_rank"], (mine["ep_rank"], first["ep_rank"])
        assert mine["params"].keys() == first["params"].keys() and mine["params"], mine[
            "params"
        ].keys()
        for name, value in first["params"].items():
            assert torch.equal(mine["params"][name], value), (
                rank,
                name,
                mine["params"][name],
                value,
            )
    # The first replica keeps its own draw.
    assert {float(v[0]) for v in results[1]["params"].values()} == {11.0, 101.0}, results[1][
        "params"
    ]
