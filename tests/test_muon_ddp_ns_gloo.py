# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

ROOT = str(Path(__file__).resolve().parents[1])
STEPS = 3
SHAPES = [(48, 32), (48, 48), (48, 48), (16, 48), (4, 16, 24), (24, 40), (48,)]


def _load(filename = "muon.py"):
    path = os.path.join(ROOT, "unsloth", "optimizers", filename)
    spec = importlib.util.spec_from_file_location("_muon_ddp_" + filename[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _params(
    seed,
    sign = 1,
    dtype = torch.float32,
):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter((torch.randn(s, generator = g) * 0.1 * sign).to(dtype)) for s in SHAPES
    ]


def _grads(
    step,
    seed,
    sign = 1,
):
    g = torch.Generator().manual_seed(1000 * seed + step)
    return [torch.randn(s, generator = g) * sign for s in SHAPES]


def _run(
    M,
    params,
    seed,
    ns_dtype,
    sign = 1,
    drop_step = None,
    zero_lr_step = None,
    other = None,
    drop = None,
    hook = False,
    sr = None,
    **kwargs,
):
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "use_muon": True},
        {"params": [p for p in params if p.ndim < 2], "use_muon": False},
    ]
    if other is not None:
        # A second Muon group with the same layout, its own contents per rank.
        groups.append({"params": [p for p in other[0] if p.ndim >= 2], "use_muon": True})
    opt = M.UnslothMuon(groups, lr = 0.02, weight_decay = 0.1, ns_dtype = ns_dtype, **kwargs)
    if hook:
        opt.register_step_pre_hook(lambda *args: None)
    if sr is not None:
        assert sr.enable_bf16_stochastic_rounding(opt, verbose = False) == len(params)
    for step in range(STEPS):
        for p, g in zip(params, _grads(step, seed, sign)):
            p.grad = None if step == drop_step and p.ndim >= 2 else g.to(p.dtype)
        for i in (drop or {}).get(step, ()):
            params[i].grad = None
        if other is not None:
            for p, g in zip(other[0], _grads(step, other[1])):
                p.grad = g
        for group in opt.param_groups:
            group["lr"] = 0.0 if step == zero_lr_step else 0.02
        opt.step()
    return opt


def _digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().float().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _worker(rank, world, port, out, ns_dtype, stack_bytes, mode):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        import torch.distributed as dist

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 60)
        )
        M = _load()
        if stack_bytes is not None:
            M._MAX_STACK_BYTES = stack_bytes
        calls, gathers, live, unreceived = [], [], [], [0]
        ns, gather, receive = M.zeropower_via_newtonschulz, M._all_gather, M.UnslothMuon._ns_receive

        def counted(X, *args, **kwargs):
            calls.append(X.shape[0])
            return ns(X, *args, **kwargs)

        def gathered(
            tensor,
            pg,
            async_op = False,
        ):
            if async_op:
                live.append(unreceived[0])
                unreceived[0] += 1
            gathers.append(async_op)
            return gather(tensor, pg, async_op = async_op)

        def received(self, *args, **kwargs):
            unreceived[0] -= 1
            return receive(self, *args, **kwargs)

        M.zeropower_via_newtonschulz = counted
        M._all_gather = gathered
        M.UnslothMuon._ns_receive = received
        subgroups = mode.startswith("subgroups")
        seed = rank if mode == "different" else 0
        sign = -1 if subgroups and rank >= 2 else 1
        run = dict(
            sign = sign,
            drop_step = 1 if mode.startswith("no_grad") and rank == 1 else None,
            # Zero lr on the dropped step: weights stay equal, only rank 1's momentum differs afterwards.
            zero_lr_step = 1 if mode == "no_grad_zero_lr" else None,
        )
        if mode == "two_groups":
            run["other"] = (_params(100 + rank), 100 + rank)
        if mode == "subsets":
            # Step 0: each rank steps a different (48, 48) matrix; step 1: both step the same one.
            run["drop"] = {0: {2 - rank}, 1: {2}}
        kwargs = dict(
            distributed_ns = True, hook = mode == "hooks" or (mode == "hook_rank0" and rank == 0)
        )
        # bf16 weights under stochastic rounding: the owner's result lands through the seeded rounding everywhere.
        dtype = torch.bfloat16 if mode == "sr" else torch.float32
        if mode == "sr":
            run["sr"] = _load("bf16_stochastic_rounding.py")
        params = _params(seed, sign, dtype)
        keep = None
        if subgroups:
            groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
            module = torch.nn.Module()
            module.weights = torch.nn.ParameterList(params)
            keep = torch.nn.parallel.DistributedDataParallel(
                module, process_group = groups[rank // 2]
            )
            if mode == "subgroups_world":
                kwargs["process_group"] = dist.group.WORLD
        elif mode != "ddp_absent":
            kwargs["process_group"] = dist.group.WORLD
        compiling = torch.compiler.is_compiling
        if mode == "compiling":
            torch.compiler.is_compiling = lambda: True
        try:
            opt = _run(M, params, seed, ns_dtype, **run, **kwargs)
            owned_calls, owned_gathers = list(calls), len(gathers)
            calls.clear()
            owned_all = params + (run["other"][0] if "other" in run else [])
            local = _params(seed, sign, dtype)
            if mode == "two_groups":
                run["other"] = (_params(100 + rank), 100 + rank)
            _run(M, local, seed, ns_dtype, **run, distributed_ns = False)
            local_all = local + (run["other"][0] if "other" in run else [])
        finally:
            torch.compiler.is_compiling = compiling
        out.put(
            dict(
                rank = rank,
                owned = _digest(owned_all),
                local = _digest(local_all),
                buffers = _digest([opt.state[p]["momentum_buffer"] for p in params if p.ndim >= 2]),
                owned_calls = owned_calls,
                local_calls = list(calls),
                gathers = owned_gathers,
                live = max(live, default = 0),
                equal = all(torch.equal(a, b) for a, b in zip(owned_all, local_all)),
            )
        )
        del keep
        dist.barrier()
        dist.destroy_process_group()
    except BaseException:
        out.put(dict(rank = rank, error = traceback.format_exc()))
        raise


def _spawn(world, ns_dtype, stack_bytes, mode):
    import torch.multiprocessing as mp

    sys.path.insert(0, ROOT)
    from tests._rendezvous_port import free_port

    out = mp.get_context("spawn").Queue()
    try:
        mp.start_processes(
            _worker,
            args = (world, free_port(), out, ns_dtype, stack_bytes, mode),
            nprocs = world,
            join = True,
            start_method = "spawn",
        )
    finally:
        rows = []
        while not out.empty():
            rows.append(out.get(timeout = 5))
        errors = [r["error"] for r in rows if "error" in r]
        assert not errors, errors
    assert len(rows) == world
    return sorted(rows, key = lambda r: r["rank"])


def _assert_local(rows):
    for r in rows:
        assert r["equal"] and r["owned"] == r["local"], r


@pytest.mark.parametrize(
    "world, ns_dtype, stack_bytes",
    [
        (2, torch.float32, None),
        (2, torch.float32, 48 * 48 * 4),
        (2, torch.bfloat16, None),
        (3, torch.float32, 48 * 48 * 4),
    ],
)
def test_owned_newton_schulz_matches_single_process(world, ns_dtype, stack_bytes):
    rows = _spawn(world, ns_dtype, stack_bytes, "replicated")
    _assert_local(rows)
    assert len({r["owned"] for r in rows}) == 1 and len({r["buffers"] for r in rows}) == 1
    single = rows[0]["local_calls"]
    per_rank = [r["owned_calls"] for r in rows]
    assert sum(sum(c) for c in per_rank) == sum(single)
    assert sum(len(c) for c in per_rank) == len(single)
    assert all(len(c) > 0 for c in per_rank)
    assert max(sum(c) for c in per_rank) < sum(single)
    assert all(r["live"] == 0 for r in rows), [(r["rank"], r["live"]) for r in rows]


def test_non_replicated_ranks_fall_back_to_local_steps():
    rows = _spawn(2, torch.float32, None, "different")
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] for r in rows)
    assert rows[0]["owned"] != rows[1]["owned"]


def test_ddp_subgroups_split_within_their_own_group():
    rows = _spawn(4, torch.float32, 48 * 48 * 4, "subgroups")
    _assert_local(rows)
    assert rows[0]["owned"] == rows[1]["owned"] != rows[2]["owned"] == rows[3]["owned"]
    assert all(sum(r["owned_calls"]) < sum(r["local_calls"]) for r in rows)


def test_world_group_over_ddp_subgroups_falls_back():
    rows = _spawn(4, torch.float32, 48 * 48 * 4, "subgroups_world")
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] for r in rows)


def test_without_process_group_or_ddp_model_steps_locally():
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "ddp_absent")
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] and r["gathers"] == 0 for r in rows)


def test_rank_without_muon_gradients_does_not_strand_its_peers():
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "no_grad")
    _assert_local(rows)
    assert rows[0]["owned"] != rows[1]["owned"]


def test_momentum_buffers_are_part_of_the_replication_check():
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "no_grad_zero_lr")
    _assert_local(rows)


def test_each_muon_group_is_checked_on_its_own():
    # Group 1 replicated, group 2 (same layout) different per rank: group 2 must not reuse group 1's verdict.
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "two_groups")
    _assert_local(rows)
    assert all(sum(r["owned_calls"]) < sum(r["local_calls"]) for r in rows)


def test_cache_hits_on_one_rank_only_recheck_on_every_rank():
    # Rank 0's cached verdict hits on step 1 while rank 1's misses: both must recheck, not strand rank 1.
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "subsets")
    _assert_local(rows)


def test_owned_newton_schulz_with_bf16_stochastic_rounding(monkeypatch):
    monkeypatch.delenv("UNSLOTH_BF16_STOCHASTIC_ROUNDING", raising = False)
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "sr")
    _assert_local(rows)
    assert len({r["owned"] for r in rows}) == 1
    assert all(sum(r["owned_calls"]) < sum(r["local_calls"]) for r in rows)


@pytest.mark.parametrize("mode", ["hooks", "hook_rank0", "compiling"])
def test_step_hooks_and_compiling_step_locally(mode):
    # A hook on any rank (TP / PP syncs, a rank-0 logger) makes every rank step locally, without stranding peers.
    rows = _spawn(2, torch.float32, 48 * 48 * 4, mode)
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] for r in rows)
    if mode == "compiling":
        assert all(r["gathers"] == 0 for r in rows)


def test_single_process_ignores_distributed_ns():
    M = _load()
    a, b = _params(0), _params(0)
    _run(M, a, 0, torch.float32, distributed_ns = True)
    _run(M, b, 0, torch.float32)
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_optim_args_distributed_ns():
    M = _load()
    assert M._parse_optim_args("unsloth_muon=1,distributed_ns=true") == {"distributed_ns": True}
    assert M._parse_optim_args("distributed_ns=0") == {"distributed_ns": False}
    with pytest.raises(ValueError):
        M._parse_optim_args("distributed_ns=maybe")
