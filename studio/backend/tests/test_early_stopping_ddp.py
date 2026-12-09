# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DDP early stopping above MAX_BEST_WEIGHTS_BYTES: only rank 0 snapshots the best weights, yet every rank ends on
them. Two CPU ranks over gloo."""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip(
        reason = "this PyTorch build has no gloo backend for two CPU ranks", allow_module_level = True
    )
mp = pytest.importorskip("torch.multiprocessing")

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _rank(rank, world, store_path, out_dir):
    sys.path.insert(0, _BACKEND)
    from core.training import early_stopping as es

    dist.init_process_group("gloo", init_method = f"file://{store_path}", rank = rank, world_size = world)
    results = {}
    try:
        limit = es.MAX_BEST_WEIGHTS_BYTES
        for case, size_limit in (("disk-rank0-only", 0), ("in-memory", limit)):
            es.MAX_BEST_WEIGHTS_BYTES = size_limit  # 0: every snapshot goes to disk, on rank 0 only
            results[case] = _run(es, rank, world, out_dir)
    finally:
        dist.destroy_process_group()
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(results, f)


def _run(es, rank, world, out_dir):
    from torch import nn

    model = nn.Linear(4, 3)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)  # DDP replicas start equal
    args = SimpleNamespace(output_dir = out_dir, process_index = rank, world_size = world)
    state = SimpleNamespace(global_step = 1, max_steps = 10, is_world_process_zero = rank == 0)
    callback = es.create_early_stopping_callback(1)
    control = SimpleNamespace(should_training_stop = False)
    callback.on_evaluate(args, state, control, metrics = {"eval_loss": 1.0}, model = model)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(3.0)  # one more (identical) step on every rank
    state.global_step = 2
    callback.on_evaluate(args, state, control, metrics = {"eval_loss": 2.0}, model = model)
    callback.on_train_end(args, state, control, model = model)
    return {
        "stopped": control.should_training_stop,
        "restored": callback.restored,
        "restore_failed": callback.restore_failed,
        "values": sorted({float(v) for p in model.parameters() for v in p.detach().flatten()}),
    }


def test_every_ddp_rank_ends_on_the_best_weights(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mp.start_processes(
        _rank,
        args = (2, str(tmp_path / "store"), str(out_dir)),
        nprocs = 2,
        join = True,
        start_method = "spawn",
    )
    results = [json.loads((out_dir / f"rank{r}.json").read_text()) for r in (0, 1)]
    for case in ("disk-rank0-only", "in-memory"):
        for r in results:
            got = r[case]
            assert got["stopped"] and got["restored"] and not got["restore_failed"], (case, results)
            # The step-1 (best) weights, not the final 4.0.
            assert got["values"] == [1.0], (case, results)
    assert not list(out_dir.glob(".studio-early-stopping-*"))
