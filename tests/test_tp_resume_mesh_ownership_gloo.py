# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel resume on a device mesh with the same widths but another rank arrangement (gloo CPU, 4 ranks,
dp 2 x tp 2): the saved rank file's shapes still match, so without the slice each rank held it would load another
rank's rows. The checkpoint records each rank's tp coordinate (and FSDP2 shard); a moved slice is refused on every
rank (or resharded from the 1-GPU optimizer.pt when present), the same mesh and an older checkpoint resume."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "_shared"))

WORLD = 4


def _mesh(transposed):
    from torch.distributed.device_mesh import DeviceMesh
    ranks = torch.arange(WORLD).reshape(2, 2)
    return DeviceMesh("cpu", ranks.t() if transposed else ranks, mesh_dim_names = ("dp", "tp"))


def _trainer(tpn, mesh, fsdp2):
    model = torch.nn.Linear(4, 2, bias = False)
    model.__dict__["_unsloth_tp_mesh"] = mesh["tp"]
    if fsdp2:
        model.__dict__["_unsloth_tp_dp_mesh"] = mesh["dp"]
    else:
        model.__dict__[tpn._DDP_MESH] = mesh["dp"]
    with torch.no_grad():
        model.weight.fill_(float(mesh["tp"].get_local_rank()))  # the tp slice this rank holds
    args = types.SimpleNamespace(should_save = False)
    return types.SimpleNamespace(model = model, args = args, optimizer = None, lr_scheduler = None)


def _case(rank, tmp, fsdp2):
    from unsloth_models_loader import load_models_module

    tpn = load_models_module("tp_native")
    out = {}
    ckpt = os.path.join(tmp, "ckpt")
    saver = _trainer(tpn, _mesh(False), fsdp2)
    tpn._tp_save_optimizer_and_scheduler(saver, ckpt)
    for label, transposed in (("same", False), ("transposed", True)):
        resumer = _trainer(tpn, _mesh(transposed), fsdp2)
        try:
            payload = tpn._tp_resume_payload(resumer, ckpt)
            held = float(resumer.model.weight[0, 0])
            loaded = float(payload["trainables"]["weight"][0, 0])
            out[label] = ("resumed", held == loaded)
        except RuntimeError as exc:
            out[label] = ("refused", "slice" in str(exc))
    # An older checkpoint (no ownership record) still resumes.
    path = tpn._ckpt_path(ckpt, rank)
    payload = torch.load(path, weights_only = False)
    payload.pop("ownership", None)
    torch.distributed.barrier()
    torch.save(payload, path)
    torch.distributed.barrier()
    resumer = _trainer(tpn, _mesh(True), fsdp2)
    try:
        tpn._tp_resume_payload(resumer, ckpt)
        out["legacy"] = "resumed"
    except RuntimeError as exc:
        out["legacy"] = f"refused: {exc}"
    return out


def _worker(rank, tmp, fsdp2):
    import datetime

    import torch.distributed as dist

    os.environ.update(RANK = str(rank), WORLD_SIZE = str(WORLD), LOCAL_RANK = str(rank))
    os.environ.setdefault("UNSLOTH_ALLOW_CPU", "1")
    dist.init_process_group(
        "gloo",
        store = dist.FileStore(os.path.join(tmp, "rendezvous"), WORLD),
        rank = rank,
        world_size = WORLD,
        timeout = datetime.timedelta(seconds = 300),
    )
    try:
        res = _case(rank, tmp, fsdp2)
    except BaseException as exc:
        import traceback
        res = {"error": f"{type(exc).__name__}: {exc}" + traceback.format_exc()[-3000:]}
    torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    dist.destroy_process_group()


@pytest.mark.parametrize("fsdp2", [False, True])
def test_resume_on_a_transposed_mesh_refuses_instead_of_loading_another_slice(fsdp2):
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch without gloo")
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, tmp, fsdp2)) for r in range(WORLD)]
        for p in procs:
            p.start()
        deadline = time.monotonic() + 300
        for p in procs:
            p.join(max(1, deadline - time.monotonic()))
            if p.is_alive():
                p.terminate()
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            if os.path.exists(os.path.join(tmp, f"result_{r}.pt"))
            else None
            for r in range(WORLD)
        ]
    for rank, res in enumerate(results):
        assert res is not None and "error" not in res, (rank, res)
    # Ranks 1 and 2 hold another tp slice on the transposed mesh (and name it); ranks 0 and 3 keep theirs and
    # refuse with them: no rank loads another rank's rows.
    got = [res["transposed"] for res in results]
    assert got == [
        ("refused", False),
        ("refused", True),
        ("refused", True),
        ("refused", False),
    ], got
    for rank, res in enumerate(results):
        assert res["same"] == ("resumed", True), (rank, res)
        assert res["legacy"] == "resumed", (rank, res)
