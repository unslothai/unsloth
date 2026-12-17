# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""native_save_optimizer on a 2-D (dp, tp) mesh with a torchao low-bit optimizer and an unevenly split parameter.

fully_shard over a TP-sharded weight gives it (_StridedShard, Shard) placements. _uneven_dtensor must see the strided
dp split, or the packed moments reach the gather unconverted and the save crashes (aten.constant_pad_nd)."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
_WORLD = 4
# 6 rows over tp = 2 give 3 per TP rank, which dp = 2 splits 2 / 1; 4096 columns keep each local moment packed.
_ROWS, _COLS = 6, 4096


def _worker(rank, port, out):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    dist.init_process_group("gloo", rank = rank, world_size = _WORLD)
    result = {}
    try:
        sys.path.insert(0, HERE)
        from test_fsdp2_native_units import _load_native

        native = _load_native()
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module
        import torchao.optim as ao
        from unsloth.models.fsdp2_torchao_optim import prepare_torchao_dtensor_optimizer

        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names = ("dp", "tp"))
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(_COLS, _ROWS, bias = False))
        full = model[0].weight.detach().clone()
        parallelize_module(model, mesh["tp"], {"0": ColwiseParallel()})
        fully_shard(model, mesh = mesh["dp"])
        result["placements"] = [type(p).__name__ for p in model[0].weight.placements]
        opt = ao.AdamW8bit(model.parameters(), lr = 1e-3)
        assert prepare_torchao_dtensor_optimizer(opt) is True
        model(torch.ones(2, _COLS)).float().sum().backward()
        opt.step()
        result["local"] = type(opt.state[model[0].weight]["exp_avg"].to_local()).__name__
        state = native.native_save_optimizer(model, opt)
        result["ok"] = True
        if rank == 0:
            entry = next(iter(state["state"].values()))
            result["saved_shape"] = tuple(entry["exp_avg"].shape)
            result["full_shape"] = tuple(full.shape)
        out.put((rank, result))
    except BaseException as exc:
        out.put((rank, {**result, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def test_uneven_strided_shard_torchao_moments_save(tmp_path):
    pytest.importorskip("torchao.optim")
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("needs gloo")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("needs FSDP2 fully_shard")
    import queue

    import torch.multiprocessing as mp

    sys.path.insert(0, REPO)
    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target = _worker, args = (r, port, out)) for r in range(_WORLD)]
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
            p.join(timeout = 30)
            if p.is_alive():
                p.kill()
    assert set(results) == set(range(_WORLD)), results
    # The case under test: a strided dp split over TP shards, with packed (not float32) local moments.
    assert results[0]["placements"] == ["_StridedShard", "Shard"], results[0]
    assert results[0]["local"] != "Tensor", results[0]
    bad = {rank: r for rank, r in results.items() if not r["ok"]}
    assert not bad, bad
    assert results[0]["saved_shape"] == results[0]["full_shape"]
