# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2 row-sharded input embedding (gloo world of 2) with an out-of-vocabulary id on one rank.

No shard owns such an id, so without a check it comes back as a silent zero row. Like nn.Embedding the
lookup must raise, on every rank together (the other rank's ids are valid, it must not hang or succeed),
and valid int32 / int64 ids must still match an unsharded nn.Embedding."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import datetime  # noqa: E402
import importlib.util  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")

HIDDEN = 8
WORLD = 2
VOCAB = 7
CASES = {
    # name: (dtype, ids of rank 0, ids of rank 1, raises)
    "too_large_rank1": (torch.long, [0, 3, 5], [2, 7], True),
    "negative_rank1": (torch.long, [0, 3, 5], [-1, 6], True),
    "too_large_rank0_rank1_empty": (torch.long, [9], [], True),
    "valid_int64": (torch.long, [0, 6, 3], [6, 0], False),
    "valid_int32": (torch.int32, [0, 6, 3], [6, 0], False),
}


def _load_row():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "unsloth", "models", "fsdp2_row_embedding.py")
    spec = importlib.util.spec_from_file_location("_unsloth_fsdp2_row_embedding_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _case(case, rank):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    row = _load_row()
    dtype, *all_ids, _ = CASES[case]
    torch.manual_seed(0)
    table = torch.nn.Embedding(VOCAB, HIDDEN)
    reference = torch.nn.Embedding(VOCAB, HIDDEN)
    reference.load_state_dict(table.state_dict())
    mesh = init_device_mesh("cpu", (WORLD,))
    fully_shard(table, mesh = mesh)
    row.install_row_sharded_embedding(table, mesh)
    ids = torch.tensor(all_ids[rank], dtype = dtype).reshape(1, -1)
    try:
        out = table(ids)
    except IndexError as exc:
        return {"file": row.__file__, "raised": str(exc)}
    mine = reference(ids.long()).detach()
    return {
        "file": row.__file__,
        "raised": None,
        "out_err": (out.detach() - mine).abs().max().item() if out.numel() else 0.0,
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
def test_row_sharded_embedding_bad_ids(case):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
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
    raises = CASES[case][-1]
    for rank in range(WORLD):
        result = results[rank]
        assert "crash" not in result, (rank, result)
        assert result["file"].startswith(expected_root), result["file"]
        if raises:
            assert result["raised"] and "outside the vocabulary [0, 7)" in result["raised"], (
                rank,
                result,
            )
        else:
            assert result["raised"] is None and result["out_err"] <= 1e-6, (rank, result)
