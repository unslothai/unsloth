# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import sys
import time

import pytest
import torch

if __import__("multiprocessing").parent_process() is not None or getattr(
    __import__("multiprocessing").current_process(), "_inheriting", False
):
    # Windows ROCm ignores CUDA_VISIBLE_DEVICES: without the HIP mask and ACCELERATE_USE_CPU, gloo crashes (0xC0000005).
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    os.environ["ACCELERATE_USE_CPU"] = "1"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_dcp_resume_gloo import (  # noqa: E402
    _diff_optims,
    _free_port,
    _full_optim,
    _init,
    _model,
    _step,
)

_PG_TIMEOUT = 20


def _case(native, dist, rank, tmp, fail_rank):
    import torch.distributed.checkpoint as dcp

    cfg = native.FSDP2Config(param_dtype = torch.float32)

    def _new(seed):
        m = native.shard_model(_model(seed), cfg)
        return m, torch.optim.AdamW(m.parameters(), lr = 1e-2, foreach = False)

    model, opt = _new(1)
    for step in (1, 2):
        _step(model, opt, step, rank)
    ckpt = os.path.join(tmp, "optimizer_dcp")
    native.native_save_optimizer_sharded(model, opt, ckpt)
    want = _full_optim(model, opt)
    dist.barrier()

    calls = []
    original_load = dcp.load

    def _counting_load(*args, **kwargs):
        calls.append(1)
        return original_load(*args, **kwargs)

    dcp.load = _counting_load
    if rank == fail_rank:

        def _broken(self, *args, **kwargs):
            raise OSError(f"injected metadata read failure on rank {rank}")

        dcp.FileSystemReader.read_metadata = _broken

    m, o = _new(2)
    res = {}
    start = time.monotonic()
    try:
        native.native_load_optimizer(m, o, ckpt)
        res["error"] = None
    except BaseException as exc:  # CheckpointException is a BaseException
        res["error"] = f"{type(exc).__name__}: {exc}"
    res["seconds"] = time.monotonic() - start
    res["dcp_load_calls"] = len(calls)
    dcp.load = original_load
    if res["error"] is None:
        got = _full_optim(m, o)
        res["optim_diff"] = _diff_optims(want, got)
        res["steps"] = sorted(
            {float(e["step"]) for e in got["state"].values() if isinstance(e, dict) and "step" in e}
        )
        res["nonzero_moments"] = all(
            bool(e["exp_avg"].abs().sum() > 0) and bool(e["exp_avg_sq"].abs().sum() > 0)
            for e in got["state"].values()
        )
    return res


def _worker(rank, world, port, out, fail_rank, tmp):
    dist = _init(rank, world, port, timeout = _PG_TIMEOUT)
    try:
        native = _load_native()
        out.put((rank, _case(native, dist, rank, tmp, fail_rank)))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        # Wait for all ranks via files, not a collective: an early exit would release a peer stuck in dcp.load.
        open(os.path.join(tmp, f"done_{rank}"), "w").close()
        deadline = time.monotonic() + 3 * _PG_TIMEOUT
        while time.monotonic() < deadline and not all(
            os.path.exists(os.path.join(tmp, f"done_{r}")) for r in range(world)
        ):
            time.sleep(0.1)
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    fail_rank,
    tmp,
    world = 2,
    timeout = 600,
):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, out, fail_rank, tmp))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    results = {}
    deadline = time.monotonic() + timeout
    try:
        while len(results) < world and time.monotonic() < deadline:
            try:
                rank, r = out.get(timeout = 5)
                results[rank] = r
            except queue.Empty:
                if all(p.exitcode is not None for p in procs):
                    break
    finally:
        for p in procs:
            p.join(timeout = 60 if len(results) == world else 5)
            if p.is_alive():
                p.kill()
    assert sorted(results) == list(
        range(world)
    ), f"ranks did not report within {timeout} s: {results}"
    for rank, r in results.items():
        print("DCP_OPTIM_AGREE", fail_rank, rank, r)
        assert "crash" not in r, r["crash"]
    return results


def test_one_rank_metadata_failure_fails_every_rank_before_dcp_load(tmp_path):
    pytest.importorskip("transformers")
    results = _run(fail_rank = 1, tmp = str(tmp_path))
    assert results[1]["error"].startswith(
        "OSError: injected metadata read failure on rank 1"
    ), results
    assert results[0]["error"].startswith("RuntimeError: "), results
    assert "rank 1 failed" in results[0]["error"], results
    assert "injected metadata read failure on rank 1" in results[0]["error"], results
    for rank, r in results.items():
        assert r["dcp_load_calls"] == 0, (rank, r)
        assert r["seconds"] < _PG_TIMEOUT / 2, (rank, r)


def test_healthy_sharded_optimizer_resume_is_bitwise(tmp_path):
    pytest.importorskip("transformers")
    for rank, r in _run(fail_rank = None, tmp = str(tmp_path)).items():
        assert r["error"] is None, (rank, r)
        assert r["dcp_load_calls"] == 1, (rank, r)
        assert r["optim_diff"] == [], (rank, r["optim_diff"])
        assert r["steps"] == [2.0], (rank, r)
        assert r["nonzero_moments"], (rank, r)
