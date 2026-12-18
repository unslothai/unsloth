# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import multiprocessing
import os
import sys
import types

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ACCELERATE_USE_CPU"] = "1"
"""AdamW4bit's stochastic-rounding seed on a 2D (data parallel, tensor parallel) mesh: FSDP2 over a TP weight
places it as (_StridedShard, Shard), and each of the four shards must draw its own noise (ordinals 0..3), not
repeat the TP rank's sequence on every data parallel rank."""

import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ["HIP_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_strided = pytest.importorskip("torch.distributed.tensor.placement_types")
if not hasattr(_strided, "_StridedShard"):
    pytest.skip("this torch has no _StridedShard", allow_module_level = True)


def _worker(rank, world, port, out):
    try:
        os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
        torch.distributed.init_process_group("gloo", rank = rank, world_size = world)
        from test_fsdp2_native_adamw_4bit_gloo import _load_adamw_4bit
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate, Shard
        from torch.distributed.tensor.placement_types import _StridedShard

        A = _load_adamw_4bit()
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names = ("dp", "tp"))
        local = torch.zeros(4, 8)
        result = {}
        for name, placements in (
            ("fsdp_tp", (_StridedShard(0, split_factor = 2), Shard(0))),
            ("replicated_dp", (Replicate(), Shard(0))),
        ):
            p = DTensor.from_local(local, mesh, placements, run_check = False)
            result[name] = A._shard_ordinal(p)
        out.put((rank, result))
    except Exception as error:  # reported to the parent
        out.put((rank, {"crash": repr(error)}))
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_fsdp_over_tp_shards_draw_distinct_rounding_seeds():
    import queue

    import torch.multiprocessing as mp
    from test_fsdp2_native_dcp_resume_gloo import _free_port

    world = 4
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _worker, args = (r, world, port, out)) for r in range(world)]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = 300)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == list(range(world)), results
    for r in results.values():
        assert "crash" not in r, r
    # Mesh coordinates (dp, tp) of ranks 0..3 are (0,0), (0,1), (1,0), (1,1).
    assert sorted(r["fsdp_tp"] for r in results.values()) == [0, 1, 2, 3], results
    # Replicas along dp keep one sequence: they must round alike.
    assert [results[k]["replicated_dp"] for k in range(world)] == [0, 1, 0, 1], results
