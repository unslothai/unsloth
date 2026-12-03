# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""tp_replica._on_rank0 (the TP / PP collective save) on a gloo CPU world of 2 with a TCPStore that
rank 0 hosts (plain env:// or tcp:// init, as the Studio launcher does; not the torchrun agent store).
Rank 0 runs the save, publishes its result, destroys the process group and exits at once, as the end
of a training script does; rank 1 reaches its store read late. Rank 1 must still read rank 0's
result: rank 0's store has to outlive it (the same guard fsdp2_save uses for its writer handshakes)."""

import datetime
import os
import pathlib
import sys
import time

import pytest

if __import__("multiprocessing").parent_process() is not None or getattr(
    __import__("multiprocessing").current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = pathlib.Path(__file__).resolve().parents[1]
DELAY_S = 1.5


def _load_tp_replica():
    """unsloth.models.tp_replica without running unsloth/__init__ (no accelerator needed)."""
    import importlib.util
    import types

    for name, path in (
        ("unsloth", ROOT / "unsloth"),
        ("unsloth.models", ROOT / "unsloth" / "models"),
    ):
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(path)]
            sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(
        "unsloth.models.tp_replica", ROOT / "unsloth" / "models" / "tp_replica.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _SlowGetStore:
    """Rank 1's view of the store: each `get` (after its `wait` returned) first sleeps."""

    def __init__(self, store):
        self._store = store

    def get(self, key):
        time.sleep(DELAY_S)
        return self._store.get(key)

    def __getattr__(self, name):
        return getattr(self._store, name)


def _worker(rank, world, port, case, out):
    import torch.distributed as dist
    dist.init_process_group(
        "gloo",
        init_method = f"tcp://127.0.0.1:{port}",
        rank = rank,
        world_size = world,
        timeout = datetime.timedelta(seconds = 60),
    )
    try:
        replica = _load_tp_replica()
        assert replica.__file__.startswith(str(ROOT)), replica.__file__
        if case == "slow_get" and rank != 0:
            store = _SlowGetStore(dist.distributed_c10d._get_default_store())
            dist.distributed_c10d._get_default_store = lambda: store
        if case in ("late_reader", "failed") and rank != 0:
            time.sleep(DELAY_S)  # still finishing its part of the gather
        key = replica._key("save")
        if case == "failed":

            def call():
                raise OSError("disk full")

            try:
                result = replica._on_rank0(key, "save_pretrained", call)
            except (OSError, RuntimeError) as exc:
                result = str(exc)
        else:
            result = replica._on_rank0(key, "save_pretrained", lambda: 42)
        out.put((rank, {"result": result}))
    except Exception as exc:
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}"}))
    finally:
        # No barrier: rank 0 tears down its store the moment it is done, as a script's end does.
        try:
            dist.destroy_process_group()
        except Exception:
            pass


@pytest.mark.skipif(
    sys.platform == "win32",
    reason = "the gloo save tests run on Linux and macOS (as test_fsdp2_save_gloo)",
)
@pytest.mark.parametrize("case", ["late_reader", "slow_get", "failed"])
def test_rank0_store_outlives_the_tp_save_readers(case):
    import torch.multiprocessing as mp

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    procs = mp.start_processes(
        _worker, args = (2, free_port(), case, out), nprocs = 2, join = False, start_method = "spawn"
    )
    deadline = time.time() + 150
    while not procs.join(timeout = 1):
        if time.time() > deadline:
            for p in procs.processes:
                p.kill()
            pytest.fail("the ranks did not finish within 150 s")
    results = {}
    while len(results) < 2:
        rank, r = out.get(timeout = 5)
        results[rank] = r
    for rank, r in results.items():
        assert "crash" not in r, (rank, r["crash"])
    if case == "failed":
        assert "disk full" in results[0]["result"], results
        assert "disk full" in results[1]["result"], results
    else:
        assert results[0]["result"] == 42 and results[1]["result"] == 42, results
