# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""apply_expert_parallel's rank-0 layout warning (gloo CPU, 4 ranks, tiny Qwen3-MoE with 4 routed experts): ep=4
on fused stacks keeps 2 per rank, so ranks 2-3 hold only zero padding experts and global rank 0 prints the warning
naming ep=2 x 2 replicas; ep=2 x 2 replicas prints none. The per-expert ModuleList layout (transformers 4.x) keeps
1 per rank at ep=4, so it is quiet there too. The check reads every rank's actual [lo, hi)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    from real_accelerator import hide_accelerators
    hide_accelerators()  # spawned gloo ranks: CPU only, also on GPU / XPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

REPO = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"


def _case_note(rank, world, tmp, ep):
    import contextlib
    import io

    from torch.distributed.device_mesh import init_device_mesh
    from test_tp_native_oracle import build, tpn
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    model = build(REPO).train()
    if ep == world:
        mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))
    else:
        mesh = init_device_mesh("cpu", (world // ep, ep), mesh_dim_names = ("ep_rep", "ep"))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        epn.apply_expert_parallel(model, mesh)
    block = tpn.moe_blocks_with_experts(model)[0]
    shard = block.__dict__.get("_unsloth_tp_expert_shard") or block.__dict__.get(
        epn._lists()._SHARD
    )
    return {
        "range": (shard.lo, shard.hi, shard.per_rank, shard.experts),
        "warned": "hold only zero padding experts" in printed.getvalue(),
        "names_ep2": 'UNSLOTH_PARALLEL="ep=2" (2 replicas of 2 ranks' in printed.getvalue(),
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
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = globals()[case](rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    case,
    world = 4,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, tmp, case, kwargs)) for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 600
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


@pytest.mark.parametrize("ep", [4, 2])
def test_rank0_warns_exactly_when_ranks_hold_only_padding(ep):
    results = _spawn("_case_note", ep = ep)
    assert all(r is not None and "error" not in r for r in results), results
    idle = [r for r in results if r["range"][0] == r["range"][1]]
    for rank, r in enumerate(results):
        assert r["warned"] == (rank == 0 and bool(idle)), (rank, ep, [x["range"] for x in results])
    if ep == 2:
        assert not idle
    elif results[0]["range"][2] == 2:  # fused stacks: max(2, ceil(4 / 4)) per rank
        assert len(idle) == 2 and results[0]["names_ep2"], [x["range"] for x in results]
