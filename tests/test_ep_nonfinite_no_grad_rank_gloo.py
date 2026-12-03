# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel fp16 GradScaler on a rank with no gradient at all (gloo CPU, 2 ranks): expert-only training over
per-expert ModuleList experts where every token routes to rank 0's expert, so rank 1's expert keeps no gradient.
Every rank's scaler must record an inf check (GradScaler.step asserts otherwise) and agree on skipping the step."""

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


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias = False) for _ in range(2)])

    def forward(self, x):
        return self.experts[0](x)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(4, 4, bias = False)
        self.embed.weight.requires_grad_(False)
        self.block = _Block()

    def forward(self, x):
        return self.block(self.embed(x))


def _case_no_grad_rank(
    rank,
    world,
    tmp,
    poison,
    adamw = False,
):
    from torch.distributed.device_mesh import DeviceMesh

    from test_ep_collective_safety_gloo import _Accelerator, _Trainer

    epn = _epn()
    torch.manual_seed(0)
    model = _Model()
    epn.apply_expert_parallel(model, DeviceMesh("cpu", torch.arange(world)))
    scaler = torch.amp.GradScaler("cpu", init_scale = 1.0)
    trainer = _Trainer(model, _Accelerator(world, scaler), world, tmp)
    assert epn.ep_trainer_setup(trainer)
    params = [p for p in model.parameters() if p.requires_grad]
    if adamw:
        # An earlier step that reached every expert: Adam keeps moments for rank 1's expert too.
        optimizer = torch.optim.AdamW(params, lr = 0.1, weight_decay = 0.1)
        for p in params:
            p.grad = torch.ones_like(p)
        optimizer.step()
        optimizer.zero_grad(set_to_none = True)
    x = torch.ones(3, 4)
    if poison and rank == 0:
        x[0, 0] = float("inf")
    loss = model(x).float().nan_to_num(posinf = 0.0, neginf = 0.0).sum()
    trainer.accelerator.backward(scaler.scale(loss))
    if not adamw:
        optimizer = torch.optim.SGD(params, lr = 1.0)
    before = [p.detach().clone() for p in params]
    moments = [optimizer.state[p]["exp_avg"].clone() for p in params] if adamw else []
    out = {"file": epn.__file__, "params": len(params)}
    out["had_grad"] = any(p.grad is not None for p in params)
    try:
        scaler.step(optimizer)
        scaler.update()
    except AssertionError as exc:
        out["crash"] = str(exc)
        return out
    out["scale"] = float(scaler.get_scale())
    out["stepped"] = any(not torch.equal(p.detach(), b) for p, b in zip(params, before))
    out["moments_moved"] = any(
        not torch.equal(optimizer.state[p]["exp_avg"], m) for p, m in zip(params, moments)
    )
    out["grad_left"] = [p.grad is not None for p in params]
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
    for r in results:
        assert r["file"].startswith(os.path.join(REPO, "unsloth")), (r["file"], REPO)


def test_a_rank_without_gradients_skips_the_step_with_its_peers():
    results = _spawn("_case_no_grad_rank", poison = True)
    _ok(results)
    assert [r["params"] for r in results] == [1, 1], results
    assert all(
        "crash" not in r for r in results
    ), results  # main: rank 1 "No inf checks were recorded"
    assert [r["scale"] for r in results] == [0.5, 0.5], results
    assert [r["stepped"] for r in results] == [False, False], results


def test_a_rank_without_gradients_steps_with_its_peers():
    results = _spawn("_case_no_grad_rank", poison = False)
    _ok(results)
    assert all("crash" not in r for r in results), results
    assert [r["scale"] for r in results] == [1.0, 1.0], results
    assert (
        results[0]["stepped"] and not results[1]["stepped"]
    ), results  # rank 1's expert gets a zero gradient


def test_a_rank_without_gradients_leaves_its_adamw_state_alone():
    """As one process: an expert no token reached keeps no gradient, so AdamW moves neither it nor its moments
    (main: the placeholder zero gradient stepped it through its stored moments and weight decay)."""
    results = _spawn("_case_no_grad_rank", poison = False, adamw = True)
    _ok(results)
    assert all("crash" not in r for r in results), results
    assert [r["scale"] for r in results] == [1.0, 1.0], results
    assert results[0]["stepped"] and results[0]["moments_moved"], results
    assert not results[1]["stepped"], results
    assert not results[1]["moments_moved"], results
    assert results[1]["grad_left"] == [False], results  # the placeholder is gone after the step
