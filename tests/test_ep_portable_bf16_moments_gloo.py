# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel portable optimizer.pt with bf16 optimizer state when one rank never stepped its shard (gloo, 2
ranks): SGD momentum is gathered with the idle shard's buffer as float32 zeros; Adam is not written (its idle shard
would take the peer's step)."""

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


def _modules():
    from unsloth_models_loader import load_models_module
    return load_models_module("ep_native"), load_models_module("portable_resume")


class _Experts(torch.nn.Module):
    def __init__(self, experts, hidden):
        super().__init__()
        self.num_experts = experts
        self.weight = torch.nn.Parameter(torch.randn(experts, hidden, hidden, dtype = torch.bfloat16))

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
        self.experts = _Experts(4, 2)

    def forward(self, x):
        index = torch.zeros(x.shape[0], 1, dtype = torch.long)
        return self.experts(x, index, torch.ones(x.shape[0], 1, dtype = x.dtype))


def _case_bf16_moments(rank, world, tmp, optim):
    from torch.distributed.device_mesh import DeviceMesh

    epn, pr = _modules()
    torch.manual_seed(0)
    model = torch.nn.Module()
    model.block = _Block()
    model.frozen = torch.nn.Parameter(torch.zeros(64, dtype = torch.bfloat16), requires_grad = False)
    epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    p = model.block.experts.weight
    if optim == "sgd":
        optimizer = torch.optim.SGD([p], lr = 1e-2, momentum = 0.9)
    else:
        optimizer = torch.optim.AdamW([p], lr = 1e-2)
    if rank == 0:  # rank 1 never steps its shard: no optimizer state there
        p.grad = torch.full_like(p, 0.5)
        optimizer.step()
    out = {"file": epn.__file__, "local": tuple(p.shape)}
    if rank == 0:
        out["want"] = {k: v.float().clone() for k, v in optimizer.state[p].items() if v.ndim}
    state, why = pr.portable_optimizer_state(model, optimizer)
    out["why"] = why
    if rank == 0 and state is not None:
        out["state"] = state["state"]["block.experts.weight"]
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


def test_bf16_moments_gather_with_a_rank_that_never_stepped():
    results = _spawn("_case_bf16_moments", optim = "sgd")
    _ok(results)
    assert [r["local"] for r in results] == [(2, 2, 2)] * 2, results
    assert [r["why"] for r in results] == [None, None], results
    state, want = results[0]["state"], results[0]["want"]
    assert set(want) == {"momentum_buffer"}, want
    for key in want:
        assert state[key].dtype == torch.float32, (key, state[key].dtype)
        assert state[key].shape == (4, 2, 2), (key, state[key].shape)
        assert torch.equal(state[key][:2], want[key]), (key, state[key][:2], want[key])
        assert not state[key][2:].any(), (key, state[key][2:])


def test_bf16_adam_with_a_rank_that_never_stepped_is_not_written():
    results = _spawn("_case_bf16_moments", optim = "adamw")
    _ok(results)
    for r in results:
        assert "state" not in r and "[0.0, 1.0]" in (r["why"] or ""), r
