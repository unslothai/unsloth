# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""DDP(find_unused_parameters = True) on a layer-skipping model: a synced micro-batch that drops every trainable
layer must not leave the reducer unfinalized (the next backward then fails with "Encountered gradient which is
undefined, but still allreduced by DDP reducer"). Two gloo ranks on CPU, gradient accumulation 2."""

from __future__ import annotations

import os
import sys

import pytest
import torch

pytest.importorskip("transformers")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # spawned ranks inherit sys.path
import _ddp_layerdrop_anchor_worker as worker  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")


def _run(anchor, plans = None):
    import torch.multiprocessing as mp
    from tests._rendezvous_port import free_port

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [
        ctx.Process(target = worker.run_rank, args = (r, port, queue, anchor, plans)) for r in range(2)
    ]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout = 300) for _ in procs)
    for p in procs:
        p.join(60)
        if p.is_alive():
            p.kill()
    return results


def test_layerdrop_step_that_skips_every_layer_trains_and_matches_one_process():
    results = _run(anchor = True)
    for rank, out in results.items():
        assert "error" not in out, (rank, out["error"])
        assert out["installed"] is True
        # Rank 0 drops every layer in steps 1 and 3, rank 1 in step 3 only.
        assert out["anchored"] == (2 if rank == 0 else 1)
    _assert_matches_reference(results, worker.reference())


def _assert_matches_reference(results, want):
    for step, expected in enumerate(want):
        for i, ref in enumerate(expected):
            for rank in range(2):
                got = results[rank]["grads"][step][i]
                got = None if got is None else torch.tensor(got)
                if ref is None:
                    # No rank used it: None, as one process leaves it. An anchor zero gradient (even an
                    # exact zero) would make AdamW step the parameter and decay its moments.
                    assert got is None, (step, i, rank, got)
                else:
                    torch.testing.assert_close(got, ref, rtol = 1e-6, atol = 1e-7)


def test_no_gradient_accumulation_keeps_ranks_in_step():
    results = _run(anchor = True, plans = worker.PLANS_NO_GA)
    for rank, out in results.items():
        assert "error" not in out, (rank, out["error"])
    # Checked before the engagement count: without the anchor the gradients are wrong.
    _assert_matches_reference(results, worker.reference(worker.PLANS_NO_GA))
    assert [results[r]["anchored"] for r in range(2)] == [1, 0]


def test_anchor_parameter_no_rank_used_keeps_no_gradient():
    results = _run(anchor = True, plans = worker.PLANS_ANCHOR_UNUSED)
    for rank, out in results.items():
        assert "error" not in out, (rank, out["error"])
    want = worker.reference(worker.PLANS_ANCHOR_UNUSED)
    assert want[1][0] is None  # layer 0's weight, the anchor, in the step rank 0 anchored
    _assert_matches_reference(results, want)
    assert [results[r]["anchored"] for r in range(2)] == [1, 0]


def test_without_the_anchor_the_next_backward_fails():
    os.environ["UNSLOTH_DDP_SKIP_ANCHOR"] = "0"
    try:
        results = _run(anchor = True)
    finally:
        os.environ.pop("UNSLOTH_DDP_SKIP_ANCHOR", None)
    errors = [out.get("error", "") for out in results.values()]
    assert all(out.get("installed") is False for out in results.values())
    assert any(
        "undefined, but still allreduced" in e or "finished reduction" in e for e in errors
    ), errors
