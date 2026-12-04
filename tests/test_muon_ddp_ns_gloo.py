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


def _params(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(s, generator = g) * 0.1) for s in SHAPES]


def _grads(step, seed):
    g = torch.Generator().manual_seed(1000 * seed + step)
    return [torch.randn(s, generator = g) for s in SHAPES]


def _run(M, params, seed, ns_dtype, **kwargs):
    groups = [
        {"params": [p for p in params if p.ndim >= 2], "use_muon": True},
        {"params": [p for p in params if p.ndim < 2], "use_muon": False},
    ]
    opt = M.UnslothMuon(groups, lr = 0.02, weight_decay = 0.1, ns_dtype = ns_dtype, **kwargs)
    for step in range(STEPS):
        for p, g in zip(params, _grads(step, seed)):
            p.grad = g.to(p.dtype)
        opt.step()
    return opt


def _digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().float().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _worker(rank, world, port, out, ns_dtype, stack_bytes, replicated):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        import torch.distributed as dist

        dist.init_process_group(
            "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
        )
        M = _load()
        if stack_bytes is not None:
            M._MAX_STACK_BYTES = stack_bytes
        calls = []
        ns = M.zeropower_via_newtonschulz

        def counted(X, *args, **kwargs):
            calls.append(X.shape[0])
            return ns(X, *args, **kwargs)

        M.zeropower_via_newtonschulz = counted
        # Replicated: the same weights and (already all-reduced) gradients everywhere, as under DDP.
        seed = 0 if replicated else rank
        params = _params(seed)
        opt = _run(M, params, seed, ns_dtype, distributed_ns = True)
        owned_calls = list(calls)
        calls.clear()
        local = _params(seed)
        _run(M, local, seed, ns_dtype, distributed_ns = False)
        out.put(
            (
                rank,
                _digest(params),
                _digest(local),
                _digest([opt.state[p]["momentum_buffer"] for p in params if p.ndim >= 2]),
                owned_calls,
                list(calls),
                all(torch.equal(a, b) for a, b in zip(params, local)),
            )
        )
        dist.barrier()
        dist.destroy_process_group()
    except BaseException:
        out.put(("error", rank, traceback.format_exc()))
        raise


def _spawn(world, *args):
    import torch.multiprocessing as mp

    sys.path.insert(0, ROOT)
    from tests._rendezvous_port import free_port

    out = mp.get_context("spawn").Queue()
    mp.start_processes(
        _worker,
        args = (world, free_port(), out, *args),
        nprocs = world,
        join = True,
        start_method = "spawn",
    )
    rows = []
    while not out.empty():
        rows.append(out.get(timeout = 5))
    errors = [r for r in rows if r[0] == "error"]
    assert not errors, errors
    return sorted(rows)


@pytest.mark.parametrize(
    "world, ns_dtype, stack_bytes",
    [
        (2, torch.float32, None),
        (
            2,
            torch.float32,
            48 * 48 * 4,
        ),  # one matrix per stack: more stacks than ranks, 3-D param split
        (2, torch.bfloat16, None),
        (3, torch.float32, 48 * 48 * 4),
    ],
)
def test_owned_newton_schulz_matches_single_process(world, ns_dtype, stack_bytes):
    rows = _spawn(world, ns_dtype, stack_bytes, True)
    assert len(rows) == world
    for rank, owned, local, _, _, _, equal in rows:
        assert equal and owned == local, (rank, owned, local)
    assert len({r[1] for r in rows}) == 1 and len({r[3] for r in rows}) == 1
    # Every stack orthogonalized once per step across the ranks, and split between them.
    single_stacks = rows[0][5]
    per_rank = [r[4] for r in rows]
    assert sum(sum(c) for c in per_rank) == sum(single_stacks)
    assert sum(len(c) for c in per_rank) == len(single_stacks)
    assert all(len(c) > 0 for c in per_rank)
    assert max(sum(c) for c in per_rank) < sum(single_stacks)


def test_non_replicated_ranks_fall_back_to_local_steps():
    # Same shapes, different weights per rank (as pipeline stages of equal layers): no ownership split.
    rows = _spawn(2, torch.float32, None, False)
    assert len(rows) == 2
    for rank, owned, local, _, owned_calls, local_calls, equal in rows:
        assert equal and owned == local, rank
        assert owned_calls == local_calls
    assert rows[0][1] != rows[1][1]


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


def test_trainer_turns_distributed_ns_on_only_under_data_parallel(monkeypatch):
    import types

    M = _load()
    model = torch.nn.Sequential(torch.nn.Linear(8, 8))
    args = types.SimpleNamespace(
        learning_rate = 1e-3,
        weight_decay = 0.0,
        adam_beta1 = 0.9,
        adam_beta2 = 0.999,
        adam_epsilon = 1e-8,
        optim = "adamw_torch",
        optim_args = "unsloth_muon=1",
    )
    monkeypatch.setattr(M, "_trainer_data_parallel", lambda: False)
    assert "distributed_ns" not in M.get_muon_cls_and_kwargs(args, model)[1]
    monkeypatch.setattr(M, "_trainer_data_parallel", lambda: True)
    assert M.get_muon_cls_and_kwargs(args, model)[1]["distributed_ns"] is True
    args.optim_args = "unsloth_muon=1,distributed_ns=false"
    assert M.get_muon_cls_and_kwargs(args, model)[1]["distributed_ns"] is False
