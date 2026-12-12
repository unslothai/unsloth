# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The vocab-parallel scorer's checkpoint replay reuses the forward's row statistics: backward runs no
statistics all-reduce, and every output and gradient stays bitwise equal to an uncheckpointed run."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"

import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.distributed._functional_collectives as funcol  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402

V, H, ROWS, TILE = 96, 16, 37, 8


def _score(head, h, t, w_logp, w_ent):
    x = h.detach().requires_grad_(True)
    logp, ent = tpn.vocab_parallel_log_probs_and_entropy(
        head, x, t, temperature = 0.7, logit_softcapping = 3.0, return_entropy = True, tile_rows = TILE
    )
    return logp, ent, x, (logp * w_logp + ent * w_ent).sum()


def _worker(rank, world, path, out):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dist.init_process_group("gloo", init_method = "file://" + path, rank = rank, world_size = world)
    try:
        torch.manual_seed(0)
        weight = torch.randn(V, H)
        g = torch.Generator().manual_seed(1)
        h = torch.randn(ROWS, H, generator = g) * 2.0
        t = torch.randint(0, V, (ROWS,), generator = g)
        w_logp, w_ent = torch.randn(ROWS, generator = g), torch.randn(ROWS, generator = g)
        width = V // world
        head = torch.nn.Linear(H, width, bias = False)
        with torch.no_grad():
            head.weight.copy_(weight[rank * width : (rank + 1) * width])
        head.weight.requires_grad_(False)
        head.__dict__["_unsloth_tp_group"] = dist.group.WORLD
        head.__dict__["_unsloth_vocab_rows"] = (rank * width, width, V)

        calls = []
        original = funcol.all_reduce

        def counted(tensor, op, group, *args, **kwargs):
            calls.append(op)
            return original(tensor, op, group, *args, **kwargs)

        funcol.all_reduce = counted
        try:
            logp, ent, x, loss = _score(head, h, t, w_logp, w_ent)
            forward = len(calls)
            loss.backward()
            backward = len(calls) - forward
            # uncheckpointed reference: one forward, its saved tensors feed backward directly
            pristine = tpn._torch_checkpoint
            tpn._torch_checkpoint = lambda: (lambda f, *a, **k: f(*a))
            try:
                r_logp, r_ent, r_x, r_loss = _score(head, h, t, w_logp, w_ent)
                r_loss.backward()
            finally:
                tpn._torch_checkpoint = pristine
        finally:
            funcol.all_reduce = original
        out[rank] = {
            "tiles": -(-ROWS // TILE),
            "forward": forward,
            "backward": backward,
            "equal": all(
                torch.equal(a, b)
                for a, b in ((logp, r_logp), (ent, r_ent), (x.grad, r_x.grad), (loss, r_loss))
            ),
        }
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available(), reason = "needs torch.distributed")
def test_checkpoint_replay_skips_statistics_all_reduces():
    world = 2
    with tempfile.TemporaryDirectory() as d:
        out = mp.Manager().dict()
        mp.spawn(_worker, args = (world, os.path.join(d, "rdzv"), out), nprocs = world, join = True)
        results = [out[r] for r in range(world)]
    for rank, res in enumerate(results):
        # forward: a max and a packed sum per tile
        assert res["forward"] == 2 * res["tiles"], (rank, res)
        # backward: only the hidden-gradient reduction of copy_to_tp; the replay repeats no statistics
        assert res["backward"] == 1, (rank, res)
        assert res["equal"], (rank, res)
