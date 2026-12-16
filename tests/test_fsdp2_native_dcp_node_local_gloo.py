# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 sharded optimizer saves (native_save_optimizer_sharded) on a gloo CPU world of 2
whose ranks report different hosts (patched _node_id), so each rank is its own node leader:

* shared storage (one directory both ranks see) saves, commits and resumes bitwise as before;
* node-local storage (each "node" its own directory) cannot hold a resumable copy: torch's DCP
  writes `.metadata` on one rank and spreads replicated entries over every rank's file. The save
  raises on every rank, and each node keeps its previous, complete copy byte for byte (before the
  fix, node 1 published a directory without `.metadata` and node 0 one missing rank 1's file);
* a shard found short after dcp.save is refused before any node swaps;
* a resume where one rank sees a sharded directory and the other does not raises on every rank
  within seconds, instead of one rank entering dcp.load alone."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_ckpt_write_failure_gloo import (  # noqa: E402
    REPO,
    _attempt,
    _bitwise,
    _load_native,
    _local_state,
    _new,
    _train,
    _tree_digest,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason = "the gloo save tests run on Linux and macOS (as test_fsdp2_save_gloo)",
)

_PG_TIMEOUT_S = 30
_FAST_S = 10  # a refused save or load raises well inside the collective timeout


def _resume(native, rank, directory, expected):
    fresh, fresh_opt = _new(native, 1)
    _train(fresh, fresh_opt, 7, rank)  # some other state, so a skipped load cannot pass
    error, elapsed = _attempt(lambda: native.native_load_optimizer(fresh, fresh_opt, directory))
    if error is not None:
        return error, elapsed
    return _bitwise(_local_state(native, fresh, fresh_opt), expected), elapsed


def _layout(tmp, rank, node_local):
    """Node r's view of the checkpoint parent: one shared directory, or its own."""
    return os.path.join(tmp, f"node{rank}" if node_local else "shared")


def _save_twice(
    native,
    dist,
    rank,
    tmp,
    node_local = False,
    truncate = False,
):
    native._node_id = lambda: f"node{rank}"  # two hosts: each rank is a node leader
    model, opt = _new(native, 1)
    _train(model, opt, 1, rank)
    # The first save goes to shared storage on both layouts, so every node starts from a complete copy.
    shared = os.path.join(tmp, "shared")
    if rank == 0:
        os.makedirs(shared, exist_ok = True)
    dist.barrier()
    native.native_save_optimizer_sharded(model, opt, os.path.join(shared, "optimizer_dcp"))
    dist.barrier()
    if node_local:
        # Node r mounts its own copy from now on.
        mine = os.path.join(tmp, f"node{rank}")
        shutil.copytree(shared, mine)
        dist.barrier()
    parent = _layout(tmp, rank, node_local)
    directory = os.path.join(parent, "optimizer_dcp")
    committed = _local_state(native, model, opt)
    digest = _tree_digest(directory)
    _train(model, opt, 2, rank)
    second = _local_state(native, model, opt)
    if truncate:
        import torch.distributed.checkpoint as dcp

        real_save = dcp.save

        def save(*args, **kwargs):
            out = real_save(*args, **kwargs)
            if rank == 0:  # a lost tail on the shared mount, after DCP reported success
                shard = os.path.join(kwargs["checkpoint_id"], "__1_0.distcp")
                with open(shard, "r+b") as f:
                    f.truncate(os.path.getsize(shard) // 2)
            return out

        dcp.save = save
    try:
        error, elapsed = _attempt(
            lambda: native.native_save_optimizer_sharded(model, opt, directory)
        )
    finally:
        if truncate:
            dcp.save = real_save
    dist.barrier()
    res = {"save_error": error, "elapsed": elapsed}
    res["kept"] = _tree_digest(directory) == digest
    res["leftovers"] = sorted(f for f in os.listdir(parent) if f != "optimizer_dcp")
    expected = committed if error is not None else second
    res["resume"], res["resume_s"] = _resume(native, rank, directory, expected)
    return res


def _case_shared(native, dist, rank, tmp):
    return _save_twice(native, dist, rank, tmp)


def _case_node_local(native, dist, rank, tmp):
    return _save_twice(native, dist, rank, tmp, node_local = True)


def _case_truncated(native, dist, rank, tmp):
    return _save_twice(native, dist, rank, tmp, truncate = True)


def _case_mixed_view(native, dist, rank, tmp):
    """Rank 1's node has no copy of the directory rank 0 resumes from."""
    model, opt = _new(native, 1)
    _train(model, opt, 1, rank)
    shared = os.path.join(tmp, "shared", "optimizer_dcp")
    native.native_save_optimizer_sharded(model, opt, shared)
    dist.barrier()
    directory = shared if rank == 0 else os.path.join(tmp, "empty", "optimizer_dcp")
    os.makedirs(directory, exist_ok = True)
    error, elapsed = _resume(native, rank, directory, _local_state(native, model, opt))
    return {"resume": error, "resume_s": elapsed}


_CASES = {
    "shared": _case_shared,
    "node_local": _case_node_local,
    "truncated": _case_truncated,
    "mixed_view": _case_mixed_view,
}


def _worker(rank, world, port, out, case, tmp):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
        UNSLOTH_FSDP2_SAVE_TIMEOUT = "120",
    )
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = _PG_TIMEOUT_S)
    )
    try:
        native = _load_native()
        assert os.path.dirname(native.__file__) == os.path.join(REPO, "unsloth", "models")
        res = _CASES[case](native, dist, rank, tmp)
        out.put((rank, res))
        dist.barrier()  # neither rank tears down while the other still reads
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    case,
    tmp,
    world = 2,
    timeout = 300,
):
    import queue

    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, out, case, tmp)) for r in range(world)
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
            p.join(timeout = 30)
            if p.is_alive():
                p.kill()
    assert sorted(results) == list(range(world)), f"{case}: ranks did not report: {results}"
    for rank, r in sorted(results.items()):
        print("DCP_NODE_LOCAL", case, rank, r)
    for r in results.values():
        assert "crash" not in r, r["crash"]
    return results


def test_shared_storage_two_hosts_saves_and_resumes(tmp_path):
    pytest.importorskip("transformers")
    results = _run("shared", str(tmp_path))
    for r in results.values():
        assert r["save_error"] is None, results
        assert r["leftovers"] == [], results
        assert r["resume"] is True, results  # the second save, bitwise


@pytest.mark.parametrize("case", ["node_local", "truncated"])
def test_incomplete_copy_is_refused_and_previous_kept_on_every_node(tmp_path, case):
    pytest.importorskip("transformers")
    results = _run(case, str(tmp_path))
    for r in results.values():
        assert r["save_error"] is not None, (case, results)  # no rank runs on
        assert r["elapsed"] < _FAST_S, (case, results)
        assert r["kept"], (case, results)  # each node's previous copy, byte for byte
        assert r["leftovers"] == [], (case, results)
        assert r["resume"] is True, (case, results)  # the previous copy, bitwise
    if case == "node_local":
        assert "node0" in results[0]["save_error"] and "__1_0.distcp" in results[0]["save_error"]
        assert "node1" in results[1]["save_error"] and ".metadata" in results[1]["save_error"]
    else:
        assert "__1_0.distcp" in results[0]["save_error"], results


def test_resume_with_mixed_views_raises_everywhere(tmp_path):
    pytest.importorskip("transformers")
    results = _run("mixed_view", str(tmp_path))
    for r in results.values():
        assert isinstance(r["resume"], str) and "node-local storage" in r["resume"], results
        assert r["resume_s"] < _FAST_S, results


def test_dcp_dir_gaps(tmp_path):
    """Unit: the completeness check names a missing .metadata, an absent file and a short one."""
    pytest.importorskip("transformers")
    import torch.distributed.checkpoint as dcp

    native = _load_native()
    d = str(tmp_path / "ckpt")
    assert native._dcp_dir_gaps(d) == [".metadata"]
    dcp.save({"a": torch.arange(64.0), "b": torch.ones(8)}, checkpoint_id = d, no_dist = True)
    assert native._dcp_dir_gaps(d) == []
    shard = next(f for f in os.listdir(d) if f.endswith(".distcp"))
    size = os.path.getsize(os.path.join(d, shard))
    with open(os.path.join(d, shard), "r+b") as f:
        f.truncate(size - 1)
    assert native._dcp_dir_gaps(d) == [f"{shard} ({size - 1} of {size} bytes)"]
    os.remove(os.path.join(d, shard))
    assert native._dcp_dir_gaps(d) == [f"{shard} (absent)"]
