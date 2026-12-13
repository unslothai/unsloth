# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""SFT token counts and accuracy on a partial final batch under pure context parallelism, two gloo ranks.

TRL gathers per-rank scalars (correct tokens, valid tokens, token counts) with
accelerator.gather_for_metrics. On a partial final batch accelerate trims the gathered vector to the
number of real rows. Under context parallelism each entry is one sequence shard of the same rows, so a
one-row tail kept only rank 0's shard: one-row eval accuracy read 0% where the whole sequence gives 50%.
"""

from __future__ import annotations

import json
import os
import types

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
pytest.importorskip("accelerate")

if not dist.is_available() or not dist.is_gloo_available():
    pytest.skip(
        reason = "torch.distributed gloo backend unavailable; the test spawns CPU gloo ranks",
        allow_module_level = True,
    )

CP = 2


def _accelerator_less_import():
    # Spawned ranks skip conftest, whose CUDA spoof lets `import unsloth` run on CPU-only runners.
    if torch.cuda.is_available():
        return
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parent / "conftest.py"
    spec = importlib.util.spec_from_file_location("_unsloth_tests_conftest", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _worker(rank, port, out_dir, rows):
    _accelerator_less_import()
    os.environ.update(
        RANK = str(rank),
        LOCAL_RANK = str(rank),
        WORLD_SIZE = str(CP),
        LOCAL_WORLD_SIZE = str(CP),
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        ACCELERATE_USE_CPU = "true",
    )
    dist.init_process_group("gloo", rank = rank, world_size = CP)
    try:
        from accelerate import Accelerator
        from unsloth import context_parallel as cp

        cp.DEVICE_TYPE_TORCH = "cpu"
        manager = cp.ContextParallelManager(CP, "ulysses")
        accelerator = Accelerator(cpu = True)
        accelerator.state.device_mesh = manager.device_mesh
        loader = accelerator.prepare(
            torch.utils.data.DataLoader(torch.arange(rows), batch_size = 2, shuffle = False)
        )
        # Rank r's shard holds r + 1 scorable tokens; a row tensor stays row-trimmed.
        local = torch.tensor(float(rank + 1))
        plain, wrapped, row_counts = [], [], []
        for batch in loader:
            plain.append(accelerator.gather_for_metrics(local).tolist())
        cp._gather_cp_shard_scalars(accelerator, manager.size)
        for batch in loader:
            wrapped.append(accelerator.gather_for_metrics(local).tolist())
            row_counts.append(len(accelerator.gather_for_metrics(batch)))
        result = {"plain": plain, "wrapped": wrapped, "rows": row_counts}
        gathered = [None] * CP
        dist.all_gather_object(gathered, result)
        if rank == 0:
            with open(os.path.join(out_dir, "result.json"), "w") as f:
                json.dump(gathered, f)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("rows", [1, 3])
def test_partial_batch_keeps_every_context_shard_scalar(tmp_path, rows):
    import torch.multiprocessing as mp

    from tests._rendezvous_port import free_port

    mp.spawn(_worker, args = (free_port(), str(tmp_path), rows), nprocs = CP, join = True)
    results = json.loads((tmp_path / "result.json").read_text())
    for result in results:
        # accelerate itself trims the one-row tail to rank 0's shard: the defect this guards against.
        assert result["plain"][-1] == [1.0], result
        assert all(step == [1.0, 2.0] for step in result["wrapped"]), result
        # Row tensors keep accelerate's trimming (CP peers share the rows).
        assert result["rows"][-1] == (2 if rows % 2 == 0 else 1), result


def test_scalar_gather_is_left_alone_with_data_parallel_replicas():
    from unsloth import context_parallel as cp

    calls = []
    accelerator = types.SimpleNamespace(
        num_processes = 4,
        gather = lambda x: calls.append("gather"),
        gather_for_metrics = lambda x, *a, **k: calls.append("gather_for_metrics"),
    )
    original = accelerator.gather_for_metrics
    # DP x CP: the last data replica may hold duplicated rows, so accelerate's trimming stays.
    cp._gather_cp_shard_scalars(accelerator, 2)
    assert accelerator.gather_for_metrics is original
    accelerator.num_processes = 2
    cp._gather_cp_shard_scalars(accelerator, 2)
    accelerator.gather_for_metrics(torch.tensor(1.0))
    accelerator.gather_for_metrics(torch.ones(2))
    accelerator.gather_for_metrics(torch.tensor(1.0), use_gather_object = True)
    assert calls == ["gather", "gather_for_metrics", "gather_for_metrics"]
    wrapped = accelerator.gather_for_metrics
    cp._gather_cp_shard_scalars(accelerator, 2)
    assert accelerator.gather_for_metrics is wrapped
