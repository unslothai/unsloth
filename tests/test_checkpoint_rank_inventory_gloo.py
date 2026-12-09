# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor / expert parallel checkpoints record their rank set (ranks.json) and a sharded FSDP2 optimizer copy its
shard inventory, written by the real savers on a gloo CPU world of 2. Studio's resume check then refuses the
checkpoint once a rank file (the last one included) or a DCP shard is gone, and still accepts it whole."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "_shared"))
STUDIO_BACKEND = os.path.join(os.path.dirname(HERE), "studio", "backend")

WORLD = 2


def _save(rank, tmp):
    import types

    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
    from unsloth_models_loader import load_models_module

    tpn = load_models_module("tp_native")
    mesh = DeviceMesh("cpu", torch.arange(WORLD).reshape(1, WORLD), mesh_dim_names = ("dp", "tp"))
    model = torch.nn.Linear(4, 2, bias = False)
    model.__dict__["_unsloth_tp_mesh"] = mesh["tp"]
    model.__dict__[tpn._DDP_MESH] = mesh["dp"]
    trainer = types.SimpleNamespace(
        model = model,
        args = types.SimpleNamespace(should_save = False),
        optimizer = None,
        lr_scheduler = None,
    )
    tpn._tp_save_optimizer_and_scheduler(trainer, os.path.join(tmp, "tp"))

    epn = load_models_module("ep_native")
    ep_mesh = init_device_mesh("cpu", (WORLD,), mesh_dim_names = ("ep",))["ep"]
    ep_model = torch.nn.Linear(2, 2, bias = False)
    setattr(ep_model, epn._EP, ep_mesh)
    epn._save_rank_state(
        ep_model, torch.optim.AdamW(ep_model.parameters()), os.path.join(tmp, "ep")
    )

    fsdp = load_models_module("fsdp2_native")
    import torch.distributed.checkpoint as dcp

    temp = os.path.join(tmp, "dcp", "optimizer_dcp.tmp-1")
    state = {"optim": {f"exp_avg_{rank}": torch.full((4,), float(rank))}}
    dcp.save(state, checkpoint_id = temp)
    torch.distributed.barrier()
    if rank == 0:
        fsdp._commit_dcp_dir(temp, os.path.join(tmp, "dcp", "optimizer_dcp"))
    torch.distributed.barrier()


def _worker(rank, tmp):
    os.environ.update(
        RANK = str(rank), WORLD_SIZE = str(WORLD), LOCAL_RANK = str(rank), LOCAL_WORLD_SIZE = str(WORLD)
    )
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), WORLD),
        rank = rank,
        world_size = WORLD,
        timeout = datetime.timedelta(seconds = 30),
    )
    try:
        _save(rank, tmp)
        res = {"ok": True}
    except BaseException as exc:
        import traceback
        res = {"crash": traceback.format_exc()[-2500:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    os._exit(0)


def _studio_resume():
    sys.path.insert(0, STUDIO_BACKEND)
    try:
        spec = importlib.util.spec_from_file_location(
            "studio_resume_rank_inventory",
            os.path.join(STUDIO_BACKEND, "core", "training", "resume.py"),
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(STUDIO_BACKEND)


def _checkpoint(root, name):
    checkpoint = os.path.join(root, f"checkpoint-{name}")
    os.makedirs(checkpoint)
    with open(os.path.join(checkpoint, "trainer_state.json"), "w") as f:
        json.dump({"global_step": 4}, f)
    torch.save({"w": torch.ones(2)}, os.path.join(checkpoint, "pytorch_model.bin"))
    torch.save({"last_epoch": 4}, os.path.join(checkpoint, "scheduler.pt"))
    return checkpoint


def test_rank_and_shard_inventories_catch_a_lost_file():
    import shutil

    import torch.distributed as dist
    from pathlib import Path

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(reason = "this torch build has no gloo backend")
    resume = _studio_resume()
    with tempfile.TemporaryDirectory() as tmp:
        ctx = multiprocessing.get_context("spawn")
        procs = [ctx.Process(target = _worker, args = (r, tmp)) for r in range(WORLD)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 150
        for p in procs:
            p.join(max(1.0, deadline - time.monotonic()))
            if p.is_alive():
                p.terminate()
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(WORLD)
        ]
        assert all(r.get("ok") for r in results), results

        for kind, sub in (("tp", "unsloth_tp"), ("ep", "unsloth_ep")):
            with open(os.path.join(tmp, kind, sub, "ranks.json")) as f:
                assert json.load(f)["world"] == WORLD
            whole = _checkpoint(tmp, f"{kind}whole")
            shutil.copytree(os.path.join(tmp, kind, sub), os.path.join(whole, sub))
            assert resume.is_resume_checkpoint_valid(Path(whole))
            lost = _checkpoint(tmp, f"{kind}lost")
            shutil.copytree(os.path.join(tmp, kind, sub), os.path.join(lost, sub))
            os.remove(
                os.path.join(lost, sub, f"rank{WORLD - 1:05d}.pt")
            )  # the last rank: a contiguous prefix
            assert not resume.is_resume_checkpoint_valid(Path(lost)), kind

        source = os.path.join(tmp, "dcp", "optimizer_dcp")
        with open(os.path.join(source, "unsloth_dcp_files.json")) as f:
            shards = json.load(f)["files"]
        assert len([n for n in shards if n.endswith(".distcp")]) == WORLD, shards
        whole = _checkpoint(tmp, "dcpwhole")
        shutil.copytree(source, os.path.join(whole, "optimizer_dcp"))
        assert resume.is_resume_checkpoint_valid(Path(whole))
        lost = _checkpoint(tmp, "dcplost")
        shutil.copytree(source, os.path.join(lost, "optimizer_dcp"))
        os.remove(
            os.path.join(
                lost, "optimizer_dcp", sorted(n for n in shards if n.endswith(".distcp"))[-1]
            )
        )
        assert not resume.is_resume_checkpoint_valid(Path(lost))
