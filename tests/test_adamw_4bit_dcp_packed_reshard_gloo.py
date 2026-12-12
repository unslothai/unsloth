# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed AdamW4bit DCP checkpoints loaded at layouts other than the saving one: three ranks (local rows that
straddle two saved shards) and column-sharded weights (tensor parallel). Each must resume to the same state as the
float32 checkpoint of the same run."""

import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_adamw_4bit_dcp_packed_gloo as base  # noqa: E402
from test_fsdp2_native_adamw_4bit_gloo import _load_adamw_4bit  # noqa: E402
from test_fsdp2_native_units import _load_native  # noqa: E402


def _column_case(rank, world, tmp):
    """2-D weights Shard(1) over the mesh, biases replicated: no FSDP, the packed rows are decoded whole."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    native, A = _load_native(), _load_adamw_4bit()
    mesh = init_device_mesh("cpu", (world,))
    out = {}
    for name in ("packed", "dense"):
        sub = os.path.join(tmp, name)
        full = torch.load(sub + ".weights.pt", weights_only = True)
        model = base._Net()
        for mod_name, mod in model.named_children():
            for pname, p in list(mod.named_parameters(recurse = False)):
                t = full[f"{mod_name}.{pname}"]
                placement = Shard(1) if t.dim() == 2 else Replicate()
                setattr(mod, pname, torch.nn.Parameter(distribute_tensor(t, mesh, [placement])))
        opt = base._opt(A, model)
        native.native_load_optimizer_sharded(model, opt, sub)
        out[name] = base._local_state(opt)
    return {
        "state_diff": base._state_diff(out["packed"], out["dense"]),
        "kinds": sorted("4" if "m_codes" in st else "32" for st in out["packed"].values()),
    }


def _worker(rank, world, port, out, tmp, mode, env):
    os.environ.update(env)
    dist = base._init(rank, world, port, timeout = 120)
    try:
        r = (
            base._reshard_case(rank, world, tmp)
            if mode == "load"
            else _column_case(rank, world, tmp)
        )
        out.put((rank, r))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    tmp,
    world,
    mode,
    timeout = 300,
):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = base._free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, out, tmp, mode, {})) for r in range(world)
    ]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = timeout)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == list(range(world)), f"ranks did not report: {results}"
    for rank, r in results.items():
        assert "crash" not in r, r["crash"]
    return results


@base._CPU_FSDP2
def test_packed_checkpoint_reshards_to_three_ranks_and_column_shards(tmp_path):
    base._run(str(tmp_path), 2, "save", {"CASE_NAME": "packed"})
    base._run(
        str(tmp_path), 2, "save", {"CASE_NAME": "dense", "UNSLOTH_ADAMW_4BIT_DCP_PACKED": "0"}
    )
    # 65 rows saved 33 / 32 load 22 / 22 / 21: rank 1's rows come from both saved shards.
    three = _run(str(tmp_path), 3, "load")
    for rank, r in three.items():
        assert r["kinds"].count("4") >= 3, (rank, r)
        assert r["state_diff"] == [] and r["weights_exact"], (rank, r)
    cols = _run(str(tmp_path), 2, "columns")
    for rank, r in cols.items():
        print("COLUMNS", rank, r)
        assert "4" in r["kinds"], (rank, r)
        assert r["state_diff"] == [], (rank, r)
