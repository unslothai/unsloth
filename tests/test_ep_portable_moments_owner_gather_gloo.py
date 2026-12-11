# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel portable optimizer.pt (gloo): each fused expert moment is gathered onto its state owner only.
Ranks that do not own it never hold the 1-GPU moment, ep groups that only replicate the experts skip the gather,
and the written state is bitwise the 1-GPU AdamW state (owner rank 0, owner rank 1 / 2 forwarded to rank 0)."""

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

E, H, EP = 4, 2, 2


def _modules():
    from unsloth_models_loader import load_models_module
    return load_models_module("ep_native"), load_models_module("portable_resume")


class _Experts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = E
        self.weight = torch.nn.Parameter(torch.randn(E, H, H))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = hidden_states.new_zeros(hidden_states.shape)
        for k in range(top_k_index.shape[1]):
            w = top_k_weights[:, k : k + 1]
            out = out + w * torch.einsum(
                "th,thg->tg", hidden_states, self.weight[top_k_index[:, k]]
            )
        return out


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = _Experts()

    def forward(self, x):
        index = torch.zeros(x.shape[0], 1, dtype = torch.long)
        return self.experts(x, index, torch.ones(x.shape[0], 1, dtype = x.dtype))


def _grad():
    return torch.arange(E * H * H, dtype = torch.float32).view(E, H, H).sub(7).mul(0.37)


def _case(rank, world, tmp, owner):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    epn, pr = _modules()
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.block = _Block()
    full = model.block.experts.weight.detach().clone()
    if world == EP:
        mesh = init_device_mesh("cpu", (world,))
    else:
        mesh = init_device_mesh("cpu", (world // EP, EP), mesh_dim_names = ("ep_rep", "ep"))
    epn.apply_expert_parallel(model, mesh)
    p = model.block.experts.weight
    ep_rank = rank % EP
    lo, hi = ep_rank * (E // EP), (ep_rank + 1) * (E // EP)
    optimizer = torch.optim.AdamW([p], lr = 1e-2)
    out = {"file": epn.__file__, "local": tuple(p.shape)}
    if owner == 0:
        # Every rank steps its shard (replicas alike): the reference is one AdamW step on the 1-GPU tensor.
        p.grad = _grad()[lo:hi].clone()
        optimizer.step()
        ref = torch.nn.Parameter(full.clone())
        ref_opt = torch.optim.AdamW([ref], lr = 1e-2)
        ref.grad = _grad()
        ref_opt.step()
        out["want"] = {k: v.clone() for k, v in ref_opt.state[ref].items()}
    elif rank == owner:
        # Only the owner holds (unstepped) state: rank 0 has none and gets it forwarded.
        g = torch.Generator().manual_seed(5)
        optimizer.state[p].update(
            step = torch.tensor(0.0),
            exp_avg = torch.randn(p.shape, generator = g),
            exp_avg_sq = torch.rand(p.shape, generator = g),
        )
        want = {}
        for key in ("exp_avg", "exp_avg_sq"):
            whole = torch.zeros(E, H, H)
            whole[lo:hi] = optimizer.state[p][key]
            want[key] = whole
        want["step"] = torch.tensor(0.0)
        out["want"] = want

    # Storage accounting: what each gather receives into and returns, per rank.
    gather, calls = epn._gather_expert, []

    def watched(
        q,
        group,
        value = None,
        dst = None,
    ):
        seen = []
        names = ("all_gather", "all_gather_into_tensor", "all_gather_single", "gather")
        real = {k: getattr(dist, k) for k in names if hasattr(dist, k)}

        def all_gather(o, *a, **k):
            seen.extend(t.untyped_storage() for t in o)
            return real["all_gather"](o, *a, **k)

        def all_gather_into_tensor(o, *a, **k):
            seen.append(o.untyped_storage())
            return real["all_gather_into_tensor"](o, *a, **k)

        def all_gather_single(o, *a, **k):
            seen.append(o.untyped_storage())
            return real["all_gather_single"](o, *a, **k)

        def gather_(
            t,
            o = None,
            *a,
            **k,
        ):
            if o is not None:
                seen.extend(x.untyped_storage() for x in o)
            return real["gather"](t, o, *a, **k)

        dist.all_gather, dist.all_gather_into_tensor, dist.gather = (
            all_gather,
            all_gather_into_tensor,
            gather_,
        )
        if "all_gather_single" in real:
            dist.all_gather_single = all_gather_single
        try:
            res = gather(q, group, value = value, dst = dst)
        finally:
            for k, v in real.items():
                setattr(dist, k, v)
        if res is not None:
            seen.append(res.untyped_storage())
        calls.append(sum({s.data_ptr(): s.nbytes() for s in seen}.values()))
        return res

    epn._gather_expert = watched
    try:
        state, why = pr.portable_optimizer_state(model, optimizer)
    finally:
        epn._gather_expert = gather
    out["why"], out["calls"] = why, calls
    if rank == 0 and state is not None:
        out["state"] = state["state"]["block.experts.weight"]
        out["groups"] = state["param_groups"]
    dist.barrier()
    return out


def _worker(rank, world, tmp, owner):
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
        res = _case(rank, world, tmp, owner)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    try:
        dist.destroy_process_group()
    except Exception:
        pass


def _spawn(world, owner):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp, owner)) for r in range(world)]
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


@pytest.mark.parametrize("world,owner", [(2, 0), (2, 1), (4, 0), (4, 2)])
def test_portable_ep_moments_gather_onto_owner_only(world, owner):
    results = _spawn(world, owner)
    assert all(r is not None and "error" not in r for r in results), results
    for r in results:  # each arm imports its own tree
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)
    assert [r["local"] for r in results] == [(E // EP, H, H)] * world, results
    assert [r["why"] for r in results] == [None] * world, results
    moment = E * H * H * 4
    for rank, r in enumerate(results):
        same_group = rank // EP == owner // EP
        if rank == owner:
            assert r["calls"] == [moment, moment], (rank, r["calls"])
        elif same_group:  # sends its slice, holds nothing gathered
            assert r["calls"] == [0, 0], (rank, r["calls"])
        else:  # a replica group: no gather at all
            assert r["calls"] == [], (rank, r["calls"])
    state, want = results[0]["state"], results[owner]["want"]
    assert set(state) == set(want), (state.keys(), want.keys())
    for key in want:
        assert torch.equal(state[key], want[key]), (key, state[key], want[key])
    assert results[0]["groups"][0]["params"] == ["block.experts.weight"], results[0]["groups"]
