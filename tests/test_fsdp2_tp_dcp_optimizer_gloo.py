# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Sharded (DCP) optimizer save + resume on a 2-D FSDP2 x TP model, 4 gloo ranks (dp = 2, tp = 2). The first
parameters (embeddings, norms) are DTensors on the 1-D dp sub-mesh, the TP linears on the dp x tp mesh;
_dcp_group used to take the first mesh, so each TP lane saved half the shards and dcp.save failed its global
plan validation."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import LLAMA, build, tpn  # noqa: E402
import test_tp_native_gloo as gloo  # noqa: E402


def _full_optim(model, opt):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict
    state = get_optimizer_state_dict(model, opt, options = StateDictOptions(full_state_dict = True))
    return {
        f"{name}.{k}": v.detach().clone()
        for name, entry in state["state"].items()
        for k, v in entry.items()
        if torch.is_tensor(v)
    }


def _case_fsdp2_tp_dcp_optimizer(rank, world, tmp):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from test_fsdp2_native_units import _load_native

    native = _load_native()
    mesh = init_device_mesh("cpu", (2, world // 2), mesh_dim_names = ("dp", "tp"))

    def _new(seed):
        torch.manual_seed(seed)
        model = build(LLAMA)
        tpn.apply_tensor_parallel(model, mesh["tp"])
        native.shard_model(model, native.FSDP2Config(param_dtype = torch.float32, mesh = mesh["dp"]))
        opt = torch.optim.AdamW(model.parameters(), lr = 1e-2, foreach = False)
        return model, opt

    model, opt = _new(0)
    meshes = {
        tuple(p.device_mesh.mesh_dim_names or ())
        for p in model.parameters()
        if hasattr(p, "device_mesh")
    }
    g = torch.Generator().manual_seed(
        7 + rank // (world // 2)
    )  # same batch on both tp ranks of a dp lane
    ids = torch.randint(3, 200, (2, 8), generator = g)
    model(input_ids = ids, labels = ids, use_cache = False).loss.backward()
    opt.step()
    opt.zero_grad(set_to_none = True)
    group = native._dcp_group(model)
    directory = os.path.join(tmp, "optimizer_dcp")
    error = None
    try:
        native.native_save_optimizer_sharded(model, opt, directory)
        dist.barrier()
        resumed, ropt = _new(1)
        # Fresh optimizer state first (the load fills existing entries).
        resumed(input_ids = ids, labels = ids, use_cache = False).loss.backward()
        ropt.step()
        ropt.zero_grad(set_to_none = True)
        native.native_load_optimizer(resumed, ropt, directory)
        want, got = _full_optim(model, opt), _full_optim(resumed, ropt)
        diff = (
            max((want[k].float() - got[k].float()).abs().max().item() for k in want)
            if want
            else None
        )
        same_keys = set(want) == set(got)
    except Exception as exc:
        error, diff, same_keys = f"{type(exc).__name__}: {str(exc)[:300]}", None, False
    return {
        "module": native.__file__,
        "meshes": sorted(meshes),
        "group_usable": group[1],
        "error": error,
        "diff": diff,
        "same_keys": same_keys,
    }


gloo.CASES["fsdp2_tp_dcp_optimizer"] = _case_fsdp2_tp_dcp_optimizer


def _worker(*args):
    gloo._worker(*args)


def test_fsdp2_x_tp_sharded_optimizer_save_and_resume():
    import tempfile

    world = 4
    ctx = multiprocessing.get_context("spawn")
    port = gloo._free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, "fsdp2_tp_dcp_optimizer", tmp, {}))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]
    print("FSDP2_TP_DCP", results)
    assert len(results[0]["meshes"]) == 2, results[0]  # dp-only and dp x tp parameters both present
    for r in results:
        assert r["error"] is None, r
        assert r["group_usable"] and r["same_keys"], r
        assert r["diff"] == 0.0, r
