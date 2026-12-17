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


def _worker(rank, port, out, opt_name):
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
        # Row-dependent gradients, so a wrong row order in the strided gather changes the saved moment.
        row_scale = torch.arange(1, _ROWS + 1, dtype = torch.float32)
        x = torch.randn(2, _COLS, generator = torch.Generator().manual_seed(1))
        expected = 0.1 * row_scale[:, None] * x.sum(0)[None, :]
        parallelize_module(model, mesh["tp"], {"0": ColwiseParallel()})
        fully_shard(model, mesh = mesh["dp"])
        result["placements"] = [type(p).__name__ for p in model[0].weight.placements]
        opt = getattr(ao, opt_name)(model.parameters(), lr = 1e-3)
        assert prepare_torchao_dtensor_optimizer(opt) is True
        # ColwiseParallel returns this TP rank's output columns, i.e. its rows of the weight.
        tp_rank, per_tp = mesh["tp"].get_local_rank(), _ROWS // 2
        local_scale = row_scale[tp_rank * per_tp : (tp_rank + 1) * per_tp]
        (model(x).float() * local_scale).sum().backward()
        opt.step()
        result["local"] = type(opt.state[model[0].weight]["exp_avg"].to_local()).__name__
        state = native.native_save_optimizer(model, opt)
        result["ok"] = True
        if rank == 0:
            entry = next(iter(state["state"].values()))
            saved = entry["exp_avg"]
            saved = saved.dequantize() if hasattr(saved, "dequantize") else saved
            saved = saved.float()
            result["saved_shape"] = tuple(saved.shape)
            # Every quantization block lies inside one 4096-wide row, so an unsharded step on the full gradient
            # gives the same blocks: the strided gather must reproduce it, rows in order.
            ref = torch.nn.Parameter(torch.zeros(_ROWS, _COLS))
            ref.grad = expected / 0.1
            ref_opt = getattr(ao, opt_name)([ref], lr = 1e-3)
            ref_opt.step()
            ref_avg = ref_opt.state[ref]["exp_avg"]
            ref_avg = (ref_avg.dequantize() if hasattr(ref_avg, "dequantize") else ref_avg).float()
            result["max_abs_err"] = float((saved - ref_avg).abs().max())
        out.put((rank, result))
    except BaseException as exc:
        out.put((rank, {**result, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


@pytest.mark.parametrize("opt_name", ["AdamW8bit", "AdamW4bit"])
def test_uneven_strided_shard_torchao_moments_save(opt_name):
    pytest.importorskip("torchao.optim")
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip(reason = "this torch build has no gloo backend for the CPU ranks")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip(reason = "this torch predates FSDP2 fully_shard")
    import queue

    import torch.multiprocessing as mp

    sys.path.insert(0, REPO)
    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target = _worker, args = (r, port, out, opt_name)) for r in range(_WORLD)]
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
    assert results[0]["saved_shape"] == (_ROWS, _COLS)
    assert results[0]["max_abs_err"] < 1e-6, results[0]
