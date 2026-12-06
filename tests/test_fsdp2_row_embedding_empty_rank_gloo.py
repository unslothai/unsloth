# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2 row-sharded input embedding (gloo world of 2) with zero-count ranks.

A rank whose batch is empty, whose ids all live on the other rank's shard, whose batch is only padding, or
whose shard of the table is empty (vocab below the world size) must still join every collective, and the
outputs and the table gradient must match an unsharded nn.Embedding fed every rank's ids."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")

HIDDEN = 8
WORLD = 2
CASES = {
    # name: (vocab, padding_idx, ids of rank 0, ids of rank 1)
    "rank1_empty": (16, None, [1, 9, 3, 12], []),
    "both_empty": (16, None, [], []),
    "rank1_ids_on_rank0_shard": (16, None, [0, 9, 15], [3, 0, 7]),
    "both_ids_on_rank1_shard": (16, None, [8, 9, 15], [12, 8]),
    "padding_only": (16, 0, [0, 0, 0], [0, 0]),
    "padding_only_rank1_empty": (16, 0, [0, 0], []),
    "empty_shard_vocab1": (1, None, [0, 0], [0]),
}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _load_row():
    """fsdp2_row_embedding.py by path: it needs only torch, the unsloth package needs a GPU."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "unsloth", "models", "fsdp2_row_embedding.py")
    spec = importlib.util.spec_from_file_location("_unsloth_fsdp2_row_embedding_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _weights(numel, rank):
    return torch.arange(numel, dtype = torch.float32) / 7.0 + rank + 1


def _case(case, rank):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    row = _load_row()

    vocab, padding_idx, *all_ids = CASES[case]
    torch.manual_seed(0)
    table = torch.nn.Embedding(vocab, HIDDEN, padding_idx = padding_idx)
    reference = torch.nn.Embedding(vocab, HIDDEN, padding_idx = padding_idx)
    reference.load_state_dict(table.state_dict())
    mesh = init_device_mesh("cpu", (WORLD,))
    fully_shard(table, mesh = mesh)
    assert row.row_sharded_embedding_problem(table, mesh) is None
    row.install_row_sharded_embedding(table, mesh)
    before = dict(row.ROW_SHARDED_CALLS)

    ids = torch.tensor(all_ids[rank], dtype = torch.long).reshape(1, -1)
    out = table(ids)
    loss = (out.reshape(-1) * _weights(out.numel(), rank)).sum()
    loss.backward()
    grad = table.weight.grad
    grad = grad.full_tensor() if isinstance(grad, DTensor) else grad

    # Unsharded reference: every rank's ids through one table, FSDP2's mean over the shard group.
    ref_loss = 0
    for r, rank_ids in enumerate(all_ids):
        x = torch.tensor(rank_ids, dtype = torch.long).reshape(1, -1)
        ref_out = reference(x)
        if r == rank:
            mine = ref_out.detach()
        ref_loss = ref_loss + (ref_out.reshape(-1) * _weights(ref_out.numel(), r)).sum() / WORLD
    ref_loss.backward()
    return {
        "file": row.__file__,
        "shape": tuple(out.shape),
        "out_err": (out.detach() - mine).abs().max().item() if out.numel() else 0.0,
        "grad_err": (grad.detach() - reference.weight.grad).abs().max().item(),
        "forward": row.ROW_SHARDED_CALLS["forward"] - before["forward"],
        "backward": row.ROW_SHARDED_CALLS["backward"] - before["backward"],
    }


def _worker(rank, port, out, case):
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    torch.set_num_threads(2)
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = WORLD, timeout = datetime.timedelta(seconds = 60)
    )
    try:
        out.put((rank, _case(case, rank)))
    except Exception as exc:
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


@pytest.mark.parametrize("case", sorted(CASES))
def test_row_sharded_embedding_zero_count_rank(case):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = _worker, args = (r, port, out, case)) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in range(WORLD):
            rank, result = out.get(timeout = 150)
            results[rank] = result
    finally:
        for p in procs:
            p.join(10)
            if p.is_alive():
                p.kill()
    expected_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rank in range(WORLD):
        result = results[rank]
        assert "crash" not in result, (rank, result)
        assert result["file"].startswith(expected_root), result["file"]
        assert result["forward"] == 1 and result["backward"] == 1, result
        assert result["shape"] == (1, len(CASES[case][2 + rank]), HIDDEN)
        assert result["out_err"] <= 1e-6, (rank, result)
        assert result["grad_err"] <= 1e-6, (rank, result)
