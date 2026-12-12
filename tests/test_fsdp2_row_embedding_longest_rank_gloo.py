# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2 row-sharded input embedding (gloo world of 2) where ranks already hold the longest batch.

Those ranks send their ids and output gradient straight to the all-gather instead of a padded copy. Outputs and
the table gradient must still match an unsharded nn.Embedding, also for a lazily negated output gradient (its
storage is not negated, so it must be resolved before the collective reads it) and for a strided one."""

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
VOCAB = 16
CASES = {
    # name: (padding_idx, ids of rank 0, ids of rank 1, grad kind)
    "equal_lengths": (None, [1, 9, 3, 12, 9], [0, 15, 7, 7, 8], "plain"),
    "equal_lengths_padding_idx": (0, [0, 9, 3, 0], [8, 0, 7, 1], "plain"),
    "uneven_longest_rank0": (None, [1, 9, 3, 12, 9], [15, 2], "plain"),
    "equal_lengths_neg_view_grad": (None, [1, 9, 3, 12], [0, 15, 7, 8], "neg_view"),
    "uneven_neg_view_grad": (None, [1, 9, 3], [0, 15, 7, 8], "neg_view"),
    "equal_lengths_strided_grad": (None, [1, 9, 3, 12], [0, 15, 7, 8], "strided"),
}


def _load_row():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "unsloth", "models", "fsdp2_row_embedding.py")
    spec = importlib.util.spec_from_file_location("_unsloth_fsdp2_row_embedding_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _grad(n, rank, kind):
    g = torch.arange(n * HIDDEN, dtype = torch.float32).reshape(1, n, HIDDEN) / 7.0 + rank + 1
    if kind == "neg_view":
        return torch._neg_view(g)  # lazily negated: the storage still holds +g
    if kind == "strided":
        return g.transpose(1, 2).contiguous().transpose(1, 2)
    return g


class _InjectGrad(torch.autograd.Function):
    """Identity forward; backward hands the given (possibly lazy / strided) gradient upstream unchanged."""

    @staticmethod
    def forward(ctx, x, g):
        ctx.g = g
        return x.view_as(x)

    @staticmethod
    def backward(ctx, _):
        return ctx.g, None


def _case(case, rank):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    row = _load_row()
    padding_idx, *all_ids, kind = CASES[case]
    torch.manual_seed(0)
    table = torch.nn.Embedding(VOCAB, HIDDEN, padding_idx = padding_idx)
    reference = torch.nn.Embedding(VOCAB, HIDDEN, padding_idx = padding_idx)
    reference.load_state_dict(table.state_dict())
    mesh = init_device_mesh("cpu", (WORLD,))
    fully_shard(table, mesh = mesh)
    row.install_row_sharded_embedding(table, mesh)
    before = dict(row.ROW_SHARDED_CALLS)
    ids = torch.tensor(all_ids[rank], dtype = torch.long).reshape(1, -1)
    out = table(ids)
    _InjectGrad.apply(out, _grad(ids.shape[1], rank, kind)).sum().backward()
    grad = table.weight.grad
    grad = grad.full_tensor() if isinstance(grad, DTensor) else grad
    for r, rank_ids in enumerate(all_ids):
        x = torch.tensor(rank_ids, dtype = torch.long).reshape(1, -1)
        ref_out = reference(x)
        if r == rank:
            mine = ref_out.detach()
        ref_out.backward(_grad(x.shape[1], r, kind).resolve_neg().contiguous() / WORLD)
    return {
        "file": row.__file__,
        "out_err": (out.detach() - mine).abs().max().item(),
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
def test_row_sharded_embedding_longest_rank_direct_gather(case):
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
    for rank in range(WORLD):
        result = results[rank]
        assert "crash" not in result, (rank, result)
        assert result["file"].startswith(expected_root), result["file"]
        assert result["forward"] == 1 and result["backward"] == 1, result
        assert result["out_err"] <= 1e-6, (rank, result)
        assert result["grad_err"] <= 1e-5, (rank, result)
