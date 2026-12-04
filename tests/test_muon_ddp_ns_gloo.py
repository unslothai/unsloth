# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UnslothMuon(distributed_ns = True) under gloo: each rank runs Newton-Schulz on its share of the stacks and
the results are all-gathered. Parameters must stay bitwise equal to the single process step, every rank
equal, every stack orthogonalized exactly once across the ranks, and non-replicated ranks must fall back."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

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
# (48, 48) twice: two matrices in one stack; the 3-D (4, 16, 24) param: experts split across stacks when capped.
SHAPES = [(48, 32), (48, 48), (48, 48), (16, 48), (4, 16, 24), (24, 40), (48,)]


def _load():
    path = os.path.join(ROOT, "unsloth", "optimizers", "muon.py")
    spec = importlib.util.spec_from_file_location("_muon_ddp_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _params(seed, sign = 1):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator = g) * 0.1 * sign) for s in SHAPES]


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
    hook = False,
    **kwargs,
):
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "use_muon": True},
        {"params": [p for p in params if p.ndim < 2], "use_muon": False},
    ]
    opt = M.UnslothMuon(groups, lr = 0.02, weight_decay = 0.1, ns_dtype = ns_dtype, **kwargs)
    if hook:
        opt.register_step_pre_hook(lambda *args: None)
    for step in range(STEPS):
        for p, g in zip(params, _grads(step, seed, sign)):
            # drop_step: no Muon gradient on this rank for one step (an unused layer, uneven inputs).
            p.grad = None if step == drop_step and p.ndim >= 2 else g.to(p.dtype)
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

        # A stranded collective fails the test after this timeout instead of hanging it.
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
            # Rounds gathered but not yet received (their buffers alive) when the next round allocates.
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
        # Replicated: the same weights and (already all-reduced) gradients everywhere, as under DDP.
        # Subgroups: two DDP replica groups {0, 1} and {2, 3} whose weights and gradients are negated.
        seed = rank if mode == "different" else 0
        sign = -1 if subgroups and rank >= 2 else 1
        run = dict(sign = sign, drop_step = 1 if mode == "no_grad" and rank == 1 else None)
        kwargs = dict(distributed_ns = True, hook = mode == "hooks")
        params = _params(seed, sign)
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
            # Both arms: torch's AdamW also branches on it.
            torch.compiler.is_compiling = lambda: True
        try:
            opt = _run(M, params, seed, ns_dtype, **run, **kwargs)
            owned_calls, owned_gathers = list(calls), len(gathers)
            calls.clear()
            local = _params(seed, sign)
            _run(M, local, seed, ns_dtype, **run, distributed_ns = False)
        finally:
            torch.compiler.is_compiling = compiling
        out.put(
            dict(
                rank = rank,
                owned = _digest(params),
                local = _digest(local),
                buffers = _digest([opt.state[p]["momentum_buffer"] for p in params if p.ndim >= 2]),
                owned_calls = owned_calls,
                local_calls = list(calls),
                gathers = owned_gathers,
                live = max(live, default = 0),
                equal = all(torch.equal(a, b) for a, b in zip(params, local)),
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
        # One matrix per stack: more stacks than ranks, the 3-D param split.
        (2, torch.float32, 48 * 48 * 4),
        (2, torch.bfloat16, None),
        (3, torch.float32, 48 * 48 * 4),
    ],
)
def test_owned_newton_schulz_matches_single_process(world, ns_dtype, stack_bytes):
    rows = _spawn(world, ns_dtype, stack_bytes, "replicated")
    _assert_local(rows)
    assert len({r["owned"] for r in rows}) == 1 and len({r["buffers"] for r in rows}) == 1
    # Every stack orthogonalized once per step across the ranks, and split between them.
    single = rows[0]["local_calls"]
    per_rank = [r["owned_calls"] for r in rows]
    assert sum(sum(c) for c in per_rank) == sum(single)
    assert sum(len(c) for c in per_rank) == len(single)
    assert all(len(c) > 0 for c in per_rank)
    assert max(sum(c) for c in per_rank) < sum(single)
    # The previous round's gather buffer is freed before the next round allocates its own.
    assert all(r["live"] == 0 for r in rows), [(r["rank"], r["live"]) for r in rows]


def test_non_replicated_ranks_fall_back_to_local_steps():
    # Same shapes, different weights per rank (as pipeline stages of equal layers): no ownership split.
    rows = _spawn(2, torch.float32, None, "different")
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] for r in rows)
    assert rows[0]["owned"] != rows[1]["owned"]


def test_ddp_subgroups_split_within_their_own_group():
    # Two DDP replica groups with negated weights (equal norms): Muon takes each DDP model's group, never WORLD.
    rows = _spawn(4, torch.float32, 48 * 48 * 4, "subgroups")
    _assert_local(rows)
    assert rows[0]["owned"] == rows[1]["owned"] != rows[2]["owned"] == rows[3]["owned"]
    assert all(sum(r["owned_calls"]) < sum(r["local_calls"]) for r in rows)


def test_world_group_over_ddp_subgroups_falls_back():
    # process_group = WORLD over two replica groups: the content checksum differs, so no split.
    rows = _spawn(4, torch.float32, 48 * 48 * 4, "subgroups_world")
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] for r in rows)


def test_without_process_group_or_ddp_model_steps_locally():
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "ddp_absent")
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] and r["gathers"] == 0 for r in rows)


def test_rank_without_muon_gradients_does_not_strand_its_peers():
    # Rank 1 has no Muon gradient on step 1: every rank steps locally there, and replicas are rechecked after.
    rows = _spawn(2, torch.float32, 48 * 48 * 4, "no_grad")
    _assert_local(rows)
    assert rows[0]["owned"] != rows[1]["owned"]


@pytest.mark.parametrize("mode", ["hooks", "compiling"])
def test_step_hooks_and_compiling_step_locally(mode):
    # Step hooks (state offloading, TP / PP syncs) may step parameter subsets; a compiled step must not gather.
    rows = _spawn(2, torch.float32, 48 * 48 * 4, mode)
    _assert_local(rows)
    assert all(r["owned_calls"] == r["local_calls"] and r["gathers"] == 0 for r in rows)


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
