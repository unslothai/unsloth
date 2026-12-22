# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 sync_ref_model checkpoint hook on two disjoint 2-rank sub-meshes ([0, 1], [2, 3]) of a
gloo world of 4: each pair writes and resumes its own moving reference (pair [2, 3] has no rank 0),
one pair saves while the other never does, a slow write outlasts the process-group timeout, and every
sync callback gets the native update while only the trainer's own reference is persisted once."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import _load_native  # noqa: E402
from test_fsdp2_native_trainer_ckpt_gloo import _free_port  # noqa: E402

WORLD = 4
FILENAME = "unsloth_synced_ref.pt"


def _linear_pair(seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))


def _trainer(native, rank, sharded, reference, calls):
    def save(output_dir):
        calls.append(("save", output_dir))

    def load(checkpoint):
        calls.append(("load", checkpoint))

    return types.SimpleNamespace(
        model = sharded,
        ref_model = reference,
        args = types.SimpleNamespace(should_save = rank == 0, sync_ref_model = True),
        _save_optimizer_and_scheduler = save,
        _load_optimizer_and_scheduler = load,
    )


def _case_resume(native, rank, root):
    from torch.distributed.device_mesh import DeviceMesh

    mesh = DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names = ("pair", "shard"))["shard"]
    pair = rank // 2
    sharded = native.shard_model(
        _linear_pair(0), native.FSDP2Config(param_dtype = torch.float32, mesh = mesh)
    )
    reference = _linear_pair(0)
    with torch.no_grad():
        for p in reference.parameters():
            p.add_(0.25 * (pair + 1))  # each pair's moving reference differs
    saved = {k: v.clone() for k, v in reference.state_dict().items()}
    calls = []
    trainer = _trainer(native, rank, sharded, reference, calls)
    native._checkpoint_synced_reference(trainer, reference)
    wrapped = trainer._save_optimizer_and_scheduler
    native._checkpoint_synced_reference(trainer, reference)  # idempotent
    res = {"idempotent": trainer._save_optimizer_and_scheduler is wrapped}

    both = os.path.join(root, f"pair{pair}", "checkpoint-2")
    os.makedirs(both, exist_ok = True)
    trainer._save_optimizer_and_scheduler(both)
    res["written_both"] = os.path.isfile(os.path.join(both, FILENAME))

    # Only pair [2, 3] saves (pair [0, 1] never enters the hook), and its writer is slower than the
    # 5 s process-group timeout: the store wait must cover it.
    alone = os.path.join(root, f"pair{pair}", "checkpoint-4")
    if pair == 1:
        os.makedirs(alone, exist_ok = True)
        original = reference.state_dict

        def slow_state_dict(*args, **kwargs):
            if rank == 2:
                time.sleep(8)
            return original(*args, **kwargs)

        reference.state_dict = slow_state_dict
        trainer._save_optimizer_and_scheduler(alone)
        reference.state_dict = original
        res["written_alone"] = os.path.isfile(os.path.join(alone, FILENAME))

    with torch.no_grad():
        for p in reference.parameters():
            p.zero_()
    trainer._load_optimizer_and_scheduler(both)
    res["restored"] = all(torch.equal(v, saved[k]) for k, v in reference.state_dict().items())
    res["calls"] = [c[0] for c in calls]
    return res


def _case_callbacks(native, rank, root):
    from torch.distributed.device_mesh import DeviceMesh
    from trl.trainer.callbacks import SyncRefModelCallback

    mesh = DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names = ("pair", "shard"))["shard"]
    sharded = native.shard_model(
        _linear_pair(0), native.FSDP2Config(param_dtype = torch.float32, mesh = mesh)
    )
    caller_model, reference = _linear_pair(1), _linear_pair(2)
    caller = SyncRefModelCallback.__new__(SyncRefModelCallback)
    caller.ref_model = caller_model
    own = SyncRefModelCallback.__new__(SyncRefModelCallback)
    own.ref_model = reference
    calls = []
    trainer = _trainer(native, rank, sharded, reference, calls)
    trainer.callback_handler = types.SimpleNamespace(callbacks = [caller, own])
    native._install_reference_sync(trainer)
    native._install_reference_sync(trainer)
    out = os.path.join(root, f"cb{rank // 2}")
    os.makedirs(out, exist_ok = True)
    trainer._save_optimizer_and_scheduler(out)
    state = torch.load(os.path.join(out, FILENAME), map_location = "cpu", weights_only = True)
    return {
        "both_native": all(
            c.__dict__.get("sync_target_model") is native._sync_replicated_reference
            for c in (caller, own)
        ),
        "persisted_own": all(torch.equal(v, reference.state_dict()[k]) for k, v in state.items()),
        "saves": [c[0] for c in calls].count("save"),
    }


def _worker(rank, world, port, out, case, root):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
        UNSLOTH_FSDP2 = "1",
        UNSLOTH_FSDP2_SAVE_TIMEOUT = "60",
    )
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 5)
    )
    try:
        if case == "callbacks":
            # Before the stub `unsloth` package: TRL's import probes find_spec("unsloth").
            import trl.trainer.callbacks  # noqa: F401
        native = _load_native()
        res = (_case_resume if case == "resume" else _case_callbacks)(native, rank, root)
        out.put((rank, res))
    except Exception as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            # Rank 0 hosts the store the slow pair still waits on: leave only once every rank is done.
            store = dist.distributed_c10d._get_default_store()
            store.add("sync_ref_test_done", 1)
            deadline = time.time() + 120
            while store.add("sync_ref_test_done", 0) < world and time.time() < deadline:
                time.sleep(0.1)
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    case,
    root,
    timeout = 180,
):
    import torch.multiprocessing as mp

    out = mp.get_context("spawn").Queue()
    procs = mp.start_processes(
        _worker,
        args = (WORLD, _free_port(), out, case, str(root)),
        nprocs = WORLD,
        join = False,
        start_method = "spawn",
    )
    deadline = time.time() + timeout
    try:
        while not procs.join(timeout = 5):
            if time.time() > deadline:
                for p in procs.processes:
                    p.kill()
                pytest.fail(
                    f"{case}: the ranks did not finish within {timeout} s (hung collective)"
                )
    except mp.ProcessExitedException as exc:
        pytest.fail(f"{case}: a rank died ({exc})")
    results = {}
    while not out.empty():
        rank, r = out.get(timeout = 5)
        results[rank] = r
    assert sorted(results) == list(range(WORLD)), results
    for r in results.values():
        assert "crash" not in r, r["crash"]
    return results


def test_sub_mesh_pairs_save_and_resume_their_own_reference(tmp_path):
    results = _run("resume", tmp_path)
    for rank, r in results.items():
        assert r["idempotent"], (rank, r)
        # Pair [2, 3] has no rank 0 (should_save is False on both): its first rank writes.
        assert r["written_both"], (rank, r)
        assert r["restored"], (rank, r)
        expected = ["save", "load"] if rank < 2 else ["save", "save", "load"]
        assert r["calls"] == expected, (rank, r)
    for rank in (2, 3):
        assert results[rank]["written_alone"], results[rank]


def test_every_sync_callback_is_native_and_the_trainer_reference_is_persisted(tmp_path):
    pytest.importorskip("trl")
    for rank, r in _run("callbacks", tmp_path).items():
        assert r["both_native"], (rank, r)
        assert r["persisted_own"], (rank, r)
        assert r["saves"] == 1, (rank, r)
