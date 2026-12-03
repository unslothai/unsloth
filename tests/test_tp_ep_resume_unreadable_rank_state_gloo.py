# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Tensor / expert parallel resume on two gloo CPU ranks when one rank's state file is damaged (truncated) or
malformed (no "layout"): every rank raises promptly, instead of the healthy rank waiting in the resume vote until
the collective timeout."""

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
sys.path.insert(0, os.path.join(HERE, "_shared"))

_TIMEOUT_S = 20  # gloo collective timeout: the fixed arms never wait for it
WORLD = 2


def _damage(path, how):
    if how == "truncated":
        with open(path, "rb") as f:
            data = f.read()
        with open(path, "wb") as f:
            f.write(data[: len(data) // 3])
    else:  # readable, but not a rank state
        torch.save({}, path)


def _tp_case(rank, tmp, how):
    import types

    from torch.distributed.device_mesh import DeviceMesh
    from unsloth_models_loader import load_models_module

    tpn = load_models_module("tp_native")
    mesh = DeviceMesh("cpu", torch.arange(WORLD).reshape(1, WORLD), mesh_dim_names = ("dp", "tp"))

    def trainer():
        model = torch.nn.Linear(4, 2, bias = False)
        model.__dict__["_unsloth_tp_mesh"] = mesh["tp"]
        model.__dict__[tpn._DDP_MESH] = mesh["dp"]
        args = types.SimpleNamespace(should_save = False)
        return types.SimpleNamespace(model = model, args = args, optimizer = None, lr_scheduler = None)

    ckpt = os.path.join(tmp, f"tp_{how}")
    tpn._tp_save_optimizer_and_scheduler(trainer(), ckpt)
    torch.distributed.barrier()
    if rank == 1:
        _damage(tpn._ckpt_path(ckpt, rank), how)
    torch.distributed.barrier()
    began = time.monotonic()
    try:
        tpn._tp_resume_payload(trainer(), ckpt)
        error = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {"error": error, "seconds": time.monotonic() - began}


def _ep_case(rank, tmp, how):
    from types import SimpleNamespace

    from torch.distributed.device_mesh import init_device_mesh
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    mesh = init_device_mesh("cpu", (WORLD,), mesh_dim_names = ("ep",))["ep"]
    model = torch.nn.Linear(2, 2, bias = False)
    setattr(model, epn._EP, mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    directory = os.path.join(tmp, f"ep_{how}")
    path = epn._rank_path(directory)
    os.makedirs(os.path.dirname(path), exist_ok = True)
    torch.save(
        {"layout": epn._layout(model), "weights": {"weight": torch.ones(2, 2)}, "optimizer": None},
        path,
    )
    if rank == 1:
        _damage(path, how)
    with torch.no_grad():
        model.weight.zero_()
    trainer = SimpleNamespace(
        model = model,
        optimizer = optimizer,
        args = SimpleNamespace(),
        save_model = lambda *a, **k: None,
        accelerator = SimpleNamespace(
            backward = lambda *a, **k: None, prepare_model = lambda *a, **k: None
        ),
    )
    assert epn.ep_trainer_setup(trainer)
    torch.distributed.barrier()
    began = time.monotonic()
    try:
        trainer._load_from_checkpoint(directory)
        error = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {
        "error": error,
        "seconds": time.monotonic() - began,
        "weight_sum": model.weight.sum().item(),
    }


def _worker(rank, tmp, kind, how):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(WORLD), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(WORLD)
    )
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    from unsloth_models_loader import load_models_module

    module = load_models_module("tp_native" if kind == "tp" else "ep_native")
    # This tree's module, not an installed unsloth.
    assert os.path.dirname(module.__file__) == os.path.join(
        os.path.dirname(HERE), "unsloth", "models"
    )
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), WORLD),
        rank = rank,
        world_size = WORLD,
        timeout = datetime.timedelta(seconds = _TIMEOUT_S),
    )
    try:
        res = (_tp_case if kind == "tp" else _ep_case)(rank, tmp, how)
    except BaseException as exc:
        import traceback
        res = {"crash": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-2000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    deadline = time.monotonic() + 3 * _TIMEOUT_S
    while time.monotonic() < deadline and not all(
        os.path.exists(os.path.join(tmp, f"result_{r}.pt")) for r in range(WORLD)
    ):
        time.sleep(0.1)
    os._exit(0)


def _spawn(kind, how):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, tmp, kind, how)) for r in range(WORLD)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 150
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.1)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(WORLD):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


@pytest.mark.parametrize("how", ["truncated", "malformed"])
@pytest.mark.parametrize("kind", ["tp", "ep"])
def test_one_unreadable_rank_state_fails_every_rank_promptly(kind, how):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(
            reason = "this torch build has no gloo backend, which the 2-rank CPU process group needs"
        )
    results = _spawn(kind, how)
    assert all(r is not None and "crash" not in r for r in results), results
    for rank, r in enumerate(results):
        assert r["error"] is not None, (rank, r)
        # The healthy rank learns of the damage through the vote, not by timing out in it.
        assert "imeout" not in r["error"] and "onnection closed" not in r["error"], (rank, r)
        assert r["seconds"] < _TIMEOUT_S / 2, (rank, r)
        if kind == "ep":
            assert r["weight_sum"] == 0.0, (rank, r)  # nothing was copied
    assert "another rank" in results[0]["error"], results
    assert "cannot read this rank's state" in results[1]["error"], results
