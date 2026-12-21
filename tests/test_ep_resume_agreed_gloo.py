# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Expert parallel Trainer resume on two gloo CPU ranks: the rank state is checked on every rank before any
rank copies from it, and each rank file is read once per resume."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "_shared"))

_TIMEOUT_S = 60  # gloo collective timeout (no arm waits it out)


def _case(rank, world, tmp):
    from types import SimpleNamespace
    from unittest import mock

    from torch.distributed.device_mesh import init_device_mesh
    from unsloth_models_loader import load_models_module

    epn = load_models_module("ep_native")
    tpn = load_models_module("tp_native")
    assert os.path.dirname(epn.__file__) == os.path.join(os.path.dirname(HERE), "unsloth", "models")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("ep",))["ep"]
    model = torch.nn.Linear(2, 2, bias = False)
    setattr(model, epn._EP, mesh)
    optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-3)
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    saved_state = optimizer.state_dict()
    out = {"error": None}
    for arm in ("valid", "mismatch"):
        directory = os.path.join(tmp, arm)
        path = epn._rank_path(directory)
        os.makedirs(os.path.dirname(path), exist_ok = True)
        # Only rank 1's saved tensor has the wrong shape in the mismatch arm.
        shape = (3, 2) if arm == "mismatch" and rank == 1 else (2, 2)
        torch.save(
            {
                "layout": epn._layout(model),
                "weights": {"weight": torch.ones(shape)},
                "optimizer": saved_state,
            },
            path,
        )
        with torch.no_grad():
            model.weight.zero_()
        optimizer.state.clear()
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
        with mock.patch.object(tpn, "_resume_torch_load", wraps = tpn._resume_torch_load) as reader:
            try:
                trainer._load_from_checkpoint(directory)
                trainer._load_optimizer_and_scheduler(directory)
                error = None
            except ValueError as exc:
                error = str(exc)
        out[arm] = {
            "error": error,
            "reads": reader.call_count,
            "weight_sum": model.weight.sum().item(),
            "optimizer_restored": bool(optimizer.state),
        }
        torch.distributed.barrier()
    return out


def _worker(rank, world, tmp):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(world), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(world)
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    from unsloth_models_loader import load_models_module

    # Imported before the rendezvous, so a slow import on one rank does not eat into the collective timeout.
    load_models_module("ep_native")
    load_models_module("tp_native")
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), world),
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = _TIMEOUT_S),
    )
    try:
        res = _case(rank, world, tmp)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}"[:600] + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    # Stay alive until every rank reported; a rank whose peer raised must not wait on it.
    deadline = time.monotonic() + 3 * _TIMEOUT_S
    while time.monotonic() < deadline and not all(
        os.path.exists(os.path.join(tmp, f"result_{r}.pt")) for r in range(world)
    ):
        time.sleep(0.1)
    os._exit(0)


def _spawn(world = 2):
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, tmp)) for r in range(world)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 120
        while any(p.is_alive() for p in procs) and time.monotonic() < deadline:
            time.sleep(0.1)
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(30)
        out = []
        for r in range(world):
            path = os.path.join(tmp, f"result_{r}.pt")
            out.append(torch.load(path, weights_only = False) if os.path.exists(path) else None)
        return out


def test_ep_resume_checks_every_rank_before_any_copy_and_reads_once():
    results = _spawn()
    assert all(r is not None and r["error"] is None for r in results), results
    for rank, r in enumerate(results):
        valid, bad = r["valid"], r["mismatch"]
        assert valid["error"] is None and valid["weight_sum"] == 4.0, r
        assert valid["optimizer_restored"], r
        # One deserialization of the rank file serves the mode check, the weights and the optimizer state.
        assert valid["reads"] == 1, r
        # Rank 1's file does not match: every rank refuses, and no rank has copied a tensor.
        assert bad["error"] is not None, r
        assert bad["weight_sum"] == 0.0, r
        assert not bad["optimizer_restored"], r
    assert "does not match this model" in results[1]["mismatch"]["error"], results
    assert "another rank" in results[0]["mismatch"]["error"], results
