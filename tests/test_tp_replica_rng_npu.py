# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Exercise TP sampling RNG synchronization on CPU with Gloo and a simulated NPU."""

import multiprocessing
import os
from types import SimpleNamespace

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_gloo import _free_port, _import_checkout_unsloth  # noqa: E402

_STATE_LEN = 16
_SOURCE_BYTE = 17


class _NpuRngRecorder:
    """Stands in for the ``torch.npu`` namespace: a rank-distinct RNG state that ``set_rng_state`` updates."""

    def __init__(self, rank):
        self.state = torch.full((_STATE_LEN,), _SOURCE_BYTE + rank, dtype = torch.uint8)
        self.get_calls = 0
        self.set_calls = 0

    def get_rng_state(self, device = None):
        self.get_calls += 1
        return self.state.clone()

    def set_rng_state(
        self,
        state,
        device = None,
    ):
        self.state = state.clone()
        self.set_calls += 1


def _case_npu_rng(rank, world):
    error = _import_checkout_unsloth()
    if error is not None:
        return {"skip": error}
    from torch.distributed.device_mesh import init_device_mesh
    from unsloth.models import tp_replica

    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))["tp"]

    model = torch.nn.Linear(1, 1)
    model.__dict__["_unsloth_tp_mesh"] = mesh  # what tpn._tp_meshes reads

    # Start with different CPU RNG states on the two ranks.
    torch.manual_seed(1000 + rank)
    cpu_before = torch.get_rng_state().clone()

    recorder = _NpuRngRecorder(rank)
    # Use a stand-in device so Gloo tests also run without the NPU extension.
    device = SimpleNamespace(type = "npu", index = rank)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tp_replica, "_device", lambda _root: device)
        patch.setattr(torch, "npu", recorder, raising = False)
        tp_replica.sync_generation_rng(model)

    return {
        "get_calls": recorder.get_calls,
        "set_calls": recorder.set_calls,
        "npu_state": recorder.state.tolist(),
        "cpu_before": cpu_before,
        "cpu_after": torch.get_rng_state().clone(),
    }


def _worker(rank, world, port, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    try:
        res = _case_npu_rng(rank, world)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
    finally:
        dist.destroy_process_group()


def _spawn(world):
    ctx = multiprocessing.get_context("spawn")
    port = _free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [ctx.Process(target = _worker, args = (r, world, port, tmp)) for r in range(world)]
        try:
            for p in procs:
                p.start()
            for p in procs:
                p.join(600)
            codes = [p.exitcode for p in procs]
            assert codes == [0] * world, f"rank exit codes {codes}"
        finally:
            for p in procs:
                if p.pid is not None and p.is_alive():
                    p.kill()
                    p.join()
        results = [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = True) for r in range(world)
        ]
    if all("skip" in result for result in results):
        pytest.skip(f"import unsloth failed on this host: {results[0]['skip']}")
    assert not any("skip" in result for result in results), results
    return results


@pytest.fixture(scope = "module")
def two_rank_results():
    return _spawn(2)


def test_sync_generation_rng_broadcasts_npu_state_to_every_rank(two_rank_results):
    results = two_rank_results
    rank0_npu = results[0]["npu_state"]
    assert rank0_npu == [_SOURCE_BYTE] * _STATE_LEN, results[0]
    for rank, res in enumerate(results):
        assert res["get_calls"] == res["set_calls"] == 1, (rank, res)
        assert res["npu_state"] == rank0_npu, (rank, res, rank0_npu)


def test_sync_generation_rng_keeps_cpu_rng_synced_to_rank0(two_rank_results):
    results = two_rank_results
    rank0_cpu_before = results[0]["cpu_before"]
    assert not torch.equal(results[1]["cpu_before"], rank0_cpu_before)
    for rank, res in enumerate(results):
        assert torch.equal(res["cpu_after"], rank0_cpu_before), (
            rank,
            "CPU RNG not synced to rank0",
        )


def test_sync_generation_rng_single_rank_is_a_noop():
    results = _spawn(1)
    res = results[0]
    assert res["get_calls"] == res["set_calls"] == 0, res
    assert res["npu_state"] == [_SOURCE_BYTE] * _STATE_LEN, res
    assert torch.equal(res["cpu_after"], res["cpu_before"]), "single-rank must not touch CPU RNG"
