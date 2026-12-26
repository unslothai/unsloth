# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""DDPOptimizer must not split a compiled block, or checkpoint recompute mismatches."""

from __future__ import annotations

import os
import queue as queue_module
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # spawned ranks inherit sys.path
import _block_compile_ddp_worker as worker  # noqa: E402

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost"),
    pytest.mark.skipif(
        tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
        reason = "block compile needs torch 2.7+",
    ),
]


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _run(recompute_miss = False):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = worker.run_rank, args = (r, port, queue, recompute_miss)) for r in range(2)
    ]
    for p in procs:
        p.start()
    results = {}
    try:
        while len(results) < len(procs):
            try:
                rank, out = queue.get(timeout = 60 if results else 900)
            except queue_module.Empty:
                break
            results[rank] = out
    finally:
        for p in procs:
            p.join(5 if len(results) < len(procs) else 120)
            if p.is_alive():
                p.kill()
    assert sorted(results) == [0, 1], results
    for out in results.values():
        assert "error" not in out, out["error"]
    return results


def test_compiled_block_is_not_split_by_ddp_optimizer():
    results = _run()
    for rank, out in results.items():
        assert out["wrapped"] == ["LlamaDecoderLayer"], out
        assert all(out["compiled"]), out
        assert out["splits"] == [], (rank, out["splits"])
        assert out["optimize_ddp"] is True
        assert len(out["losses"]) == 2 and out["grad_sum"] > 0
    assert results[0]["grad_sum"] == pytest.approx(results[1]["grad_sum"], rel = 1e-6)


def test_checkpoint_recompute_that_recompiles_matches_the_forward():
    results = _run(recompute_miss = True)
    for out in results.values():
        assert out["splits"] == [], out
        assert len(out["losses"]) == 2 and out["grad_sum"] > 0
    assert results[0]["grad_sum"] == pytest.approx(results[1]["grad_sum"], rel = 1e-6)
