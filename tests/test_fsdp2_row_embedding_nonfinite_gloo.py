# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2 row-sharded input embedding (gloo world of 2): a NaN / Inf gradient stays on the row it belongs to.

Every rank gathers the output gradient of every rank's tokens and drops the ones it does not own (another
rank's tokens and padding). A dropped token's gradient must not reach any local row: a NaN / Inf on a padding
token or on a token owned by the other rank leaves local row 0 finite. The gradient must match an unsharded
nn.Embedding fed every rank's ids (FSDP2's mean over the shard group), NaN where the dense one is NaN, in
float32 and bfloat16, with uneven token counts and an empty rank."""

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
VOCAB = 16  # rank 0 owns ids 0..7, rank 1 owns 8..15
NAN, INF = float("nan"), float("inf")
CASES = {
    # name: (padding_idx, ids of rank 0, ids of rank 1, {(rank, position): nonfinite gradient value})
    "nan_on_padding": (3, [3, 1, 9, 3], [12, 5, 0], {(0, 0): NAN}),
    "nan_on_padding_owned_by_peer": (11, [2, 11, 0], [11, 8, 4], {(1, 0): NAN}),
    "nan_on_peer_token": (None, [9, 1, 8], [2, 12, 0], {(0, 0): NAN}),
    "inf_on_peer_token_rank1_empty": (None, [10, 0, 4, 8], [], {(0, 0): INF}),
    "inf_and_nan_uneven": (5, [13, 5, 0, 7, 8], [1], {(0, 0): -INF, (0, 1): NAN}),
    "finite_uneven": (None, [1, 9, 3, 12, 0], [8, 2], {}),
    "finite_rank0_empty": (0, [], [0, 9, 0, 3], {}),
}


def _load_row():
    """fsdp2_row_embedding.py by path: it needs only torch, the unsloth package needs a GPU."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "unsloth", "models", "fsdp2_row_embedding.py")
    spec = importlib.util.spec_from_file_location("_unsloth_fsdp2_row_embedding_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _grad_out(rank, n, poison, dtype):
    g = torch.arange(n * HIDDEN, dtype = torch.float32).reshape(1, n, HIDDEN) / 7.0 + rank + 1
    for (r, pos), value in poison.items():
        if r == rank:
            g[0, pos, :] = value
    return g.to(dtype)


def _case(case, dtype_name, rank):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    row = _load_row()
    dtype = getattr(torch, dtype_name)
    padding_idx, ids0, ids1, poison = CASES[case]
    all_ids = [ids0, ids1]
    torch.manual_seed(0)
    table = torch.nn.Embedding(VOCAB, HIDDEN, padding_idx = padding_idx).to(dtype)
    reference = torch.nn.Embedding(VOCAB, HIDDEN, padding_idx = padding_idx)
    reference.load_state_dict({k: v.float() for k, v in table.state_dict().items()})
    mesh = init_device_mesh("cpu", (WORLD,))
    fully_shard(table, mesh = mesh)
    assert row.row_sharded_embedding_problem(table, mesh) is None
    lo, hi = row.install_row_sharded_embedding(table, mesh)
    before = dict(row.ROW_SHARDED_CALLS)

    ids = torch.tensor(all_ids[rank], dtype = torch.long).reshape(1, -1)
    out = table(ids)
    out.backward(_grad_out(rank, ids.shape[1], poison, dtype))
    local = table.weight.grad.to_local().detach().float()
    grad = table.weight.grad
    grad = (grad.full_tensor() if isinstance(grad, DTensor) else grad).detach().float()

    # Unsharded float32 reference: every rank's ids and output gradients, FSDP2's mean over the shard group.
    for r, rank_ids in enumerate(all_ids):
        x = torch.tensor(rank_ids, dtype = torch.long).reshape(1, -1)
        g = _grad_out(r, x.shape[1], poison, dtype).float()
        reference(x).backward(g / WORLD)
    ref = reference.weight.grad.detach()
    tol = 1e-6 if dtype == torch.float32 else 2e-2
    finite_ref = torch.isfinite(ref)
    return {
        "file": row.__file__,
        "lo": lo,
        "hi": hi,
        "nonfinite_match": bool(torch.equal(torch.isfinite(grad), finite_ref)),
        "local_row0_finite": bool(torch.isfinite(local[0]).all()) if hi > lo else True,
        "ref_row0_finite": bool(finite_ref[lo].all()) if hi > lo else True,
        "grad_err": (grad - ref).abs().where(finite_ref, 0).max().item()
        / max(1.0, ref.abs().where(finite_ref, 0).max().item()),
        "tol": tol,
        "forward": row.ROW_SHARDED_CALLS["forward"] - before["forward"],
        "backward": row.ROW_SHARDED_CALLS["backward"] - before["backward"],
    }


def _worker(rank, port, out, case, dtype_name):
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = str(port))
    torch.set_num_threads(2)
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", rank = rank, world_size = WORLD, timeout = datetime.timedelta(seconds = 60)
    )
    try:
        out.put((rank, _case(case, dtype_name, rank)))
    except Exception as exc:
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_row_sharded_embedding_nonfinite_grad_stays_on_its_row(case, dtype_name):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, port, out, case, dtype_name)) for r in range(WORLD)
    ]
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
        # The dense reference keeps every local row 0 here finite: the sharded one must too.
        assert result["ref_row0_finite"], (rank, result)
        assert result["local_row0_finite"], (rank, result)
        assert result["nonfinite_match"], (rank, result)
        assert result["grad_err"] <= result["tol"], (rank, result)
