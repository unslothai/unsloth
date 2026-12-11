# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""apply_expert_parallel refuses on every rank when one rank refuses (gloo CPU, 2 ranks, fp32): no rank
shards its experts and walks into collectives a refusing peer never enters."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

REPO = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"
EXPERTS = ".mlp.experts."  # fused stacks on transformers 5, per-expert Linear lists on 4.x


def _case(rank, world, tmp, stale_rank):
    from torch.distributed.device_mesh import init_device_mesh

    from test_tp_native_oracle import build
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    lists = load_models_module("ep_expert_lists")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    model = build(REPO, lora = False)
    shapes = {k: tuple(p.shape) for k, p in model.named_parameters() if EXPERTS in k}
    numel = sum(
        p.numel() for k, p in model.named_parameters() if EXPERTS in k and p.device.type != "meta"
    )
    out = {"ep_native": epn.__file__, "shapes": shapes, "numel": numel}
    if rank == stale_rank:
        # A stand-in kept for another rank of this mesh: check_remote_layout refuses it on this rank only.
        name, p = next((k, p) for k, p in model.named_parameters() if EXPERTS in k)
        setattr(
            p,
            lists._REMOTE,
            (tuple(p.shape), ("stale", world, (rank + 1) % world, tuple(range(world)))),
        )
        out["stale"] = name
    try:
        epn.apply_expert_parallel(model, mesh)
        out["error"] = None
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["after"] = {k: tuple(p.shape) for k, p in model.named_parameters() if EXPERTS in k}
    out["numel_after"] = sum(
        p.numel() for k, p in model.named_parameters() if EXPERTS in k and p.device.type != "meta"
    )
    out["is_ep"] = epn.is_expert_parallel(model)
    if out["error"] is None:
        with torch.no_grad():
            model(input_ids = torch.arange(6).view(1, 6) + 3 * rank, use_cache = False)
        out["forward"] = True
    return out


def _worker(rank, world, tmp, kwargs):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        res = _case(rank, world, tmp, **kwargs)
    except BaseException as exc:  # a rank must report, not vanish
        import traceback
        res = {"crash": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-4000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


def _spawn(
    world = 2,
    timeout = 240,
    **kwargs,
):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, kwargs)) for r in range(world)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + timeout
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


def test_ep_apply_one_rank_refusing_refuses_every_rank_unchanged():
    results = _spawn(stale_rank = 1)
    assert all(r is not None and "crash" not in r for r in results), results
    here = os.path.dirname(HERE)
    for r in results:
        assert r["ep_native"].startswith(here), (r["ep_native"], here)  # this tree's code
    zero, one = results
    assert one["error"] is not None and "same ep mesh" in one["error"], one["error"]
    assert zero["error"] is not None, "rank 0 sharded while rank 1 refused"
    assert "rank 1" in zero["error"] and "same ep mesh" in zero["error"], zero["error"]
    for r in results:
        assert not r["is_ep"] and r["after"] == r["shapes"], r


def test_ep_apply_all_ranks_valid_still_shards():
    results = _spawn(stale_rank = -1)
    assert all(r is not None and "crash" not in r for r in results), results
    for r in results:
        assert r["error"] is None and r["is_ep"] and r.get("forward"), r
        # each rank keeps half of the routed experts' weights in memory
        assert r["numel"] and r["numel_after"] * 2 == r["numel"], (r["numel"], r["numel_after"])
