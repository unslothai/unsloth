# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Layout-portable optimizer.pt: expert parallel shards with different Adam steps, and a named optimizer whose
parameter group splits into one-parameter parts (gloo, 2 ranks)."""

import copy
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
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "_shared"))

from test_ep_portable_bf16_moments_gloo import _Block  # noqa: E402


def _modules():
    from unsloth_models_loader import load_models_module
    return (
        load_models_module("ep_native"),
        load_models_module("portable_resume"),
        load_models_module("fsdp2_native"),
    )


def _case_expert_clocks(
    rank,
    world,
    tmp,
    apart,
    idle = False,
):
    from torch.distributed.device_mesh import DeviceMesh

    epn, pr, _ = _modules()
    model = torch.nn.Module()
    model.block = _Block().float()
    epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    bank = model.block.experts.weight
    optimizer = torch.optim.AdamW([bank], lr = 0.01, weight_decay = 0)
    # apart: rank 1's experts get a gradient on the first step only (Adam step 1 vs rank 0's 8).
    # idle: rank 1's experts never get a gradient, so its optimizer holds no state for them.
    for step in range(8):
        bank.grad = torch.ones_like(bank) if rank == 0 or step == 0 or not apart else None
        if idle and rank == 1:
            bank.grad = None
        optimizer.step()
    state, why = pr.portable_optimizer_state(model, optimizer)
    out = {"file": pr.__file__, "why": why, "state": state is not None}
    if state is not None:
        out["step"] = float(state["state"]["block.experts.weight"]["step"])
    return out


def _case_named_split_group(rank, world, tmp):
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard, distribute_tensor

    _, pr, fsdp2 = _modules()
    mesh = DeviceMesh("cpu", torch.arange(world))

    def optimizer(model):
        # Named, and not in module order: b before a.
        return torch.optim.SGD([("b", model.b), ("a", model.a)], lr = 0.1, momentum = 0.9)

    src = torch.nn.Module()
    src.a = torch.nn.Parameter(torch.zeros(4))
    src.b = torch.nn.Parameter(torch.zeros(4))
    src_opt = optimizer(src)
    src.a.grad = torch.full_like(src.a, 3)
    src.b.grad = torch.full_like(src.b, -7)
    src_opt.step()
    saved = copy.deepcopy(src_opt.state_dict())
    dst = torch.nn.Module()
    dst.a = torch.nn.Parameter(distribute_tensor(src.a.detach().clone(), mesh, [Shard(0)]))
    dst.b = torch.nn.Parameter(src.b.detach().clone())
    opt = optimizer(dst)
    # The mixed DTensor / plain group splits into two one-parameter groups.
    assert fsdp2._split_mixed_param_groups(opt) == 1
    pr.portable_load_optimizer(dst, opt, saved)
    for model, optim in ((dst, opt), (src, src_opt)):
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        optim.step()
    return {
        "file": pr.__file__,
        "a": dst.a.full_tensor().clone(),
        "b": dst.b.detach().clone(),
        "ref_a": src.a.detach().clone(),
        "ref_b": src.b.detach().clone(),
    }


def _case_stage_groups(rank, world, tmp, lrs):
    # Pipeline stages: each rank holds one layer and its own one-group optimizer.
    _, pr, _ = _modules()
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(world)])
    model.blocks[rank] = torch.nn.Linear(1, 1, bias = False)
    weight = model.blocks[rank].weight
    optimizer = torch.optim.SGD([weight], lr = lrs[rank], momentum = 0.5)
    weight.grad = torch.ones_like(weight)
    optimizer.step()
    state, why = pr.portable_optimizer_state(model, optimizer)
    out = {"file": pr.__file__, "why": why, "state": state is not None}
    if state is not None:
        out["groups"] = [(g["lr"], g["params"]) for g in state["param_groups"]]
    return out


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


def test_expert_shards_that_stepped_apart_are_not_written_in_one_gpu_form():
    # One 1-GPU step for both shards mis-scales one shard's next update; rescaling its moments can flip its sign.
    results = _spawn("_case_expert_clocks", apart = True)
    _ok(results)
    for r in results:
        assert r["state"] is False and "stepped apart" in (r["why"] or ""), r
    results = _spawn("_case_expert_clocks", apart = False)
    _ok(results)
    assert [r["why"] for r in results] == [None, None], results
    assert results[0]["state"] and results[0]["step"] == 8.0, results


def test_named_optimizer_split_into_single_parameter_groups_keeps_each_momentum():
    results = _spawn("_case_named_split_group")
    _ok(results)
    for r in results:
        # The one-parameter parts passed the module-order check, so a and b swapped momentum buffers.
        assert torch.equal(r["a"], r["ref_a"]), (r["a"], r["ref_a"])
        assert torch.equal(r["b"], r["ref_b"]), (r["b"], r["ref_b"])


def test_expert_shard_that_never_stepped_is_not_written_at_its_peers_step():
    results = _spawn("_case_expert_clocks", apart = False, idle = True)
    _ok(results)
    for r in results:
        assert r["state"] is False and "stepped apart" in (r["why"] or ""), r
        assert "[0.0, 8.0]" in r["why"], r


def test_stage_groups_with_different_hyperparameters_are_not_merged():
    # Merged by index, the 1-GPU group kept stage 0's lr, so stage 1 resumed with a 10x update.
    results = _spawn("_case_stage_groups", lrs = (0.01, 0.001))
    _ok(results)
    for r in results:
        assert r["state"] is False and "different hyperparameters" in (r["why"] or ""), r
        assert "lr = 0.01 vs 0.001 for blocks.1.weight" in r["why"], r
    results = _spawn("_case_stage_groups", lrs = (0.01, 0.01))
    _ok(results)
    assert [r["why"] for r in results] == [None, None], results
    assert results[0]["groups"] == [(0.01, ["blocks.0.weight", "blocks.1.weight"])], results
