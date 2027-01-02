# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rollout_batch_order_worker.py")


def _run(out, layout):
    from tests._rendezvous_port import free_port

    out.mkdir()
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_PARALLEL", "UNSLOTH_FSDP2", "RANK", "WORLD_SIZE", "LOCAL_RANK")
        and not (k.startswith("UNSLOTH_") and k.endswith("_SIZE"))
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", UNSLOTH_COMPILE_LOCATION = str(out / "c")
    )
    nproc = 1 if layout == "one" else 2
    cmd = [sys.executable]
    if nproc > 1:
        cmd += [
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            "2",
            "--master-port",
            str(free_port()),
        ]
    proc = subprocess.run(
        cmd + [WORKER, str(out), ROOT, layout],
        env = env,
        cwd = str(out),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    return [
        json.loads((out / f"result_{rank}.json").read_text(encoding = "utf-8"))
        for rank in range(nproc)
    ]


def test_every_trainer_reads_the_batches_of_one_process(tmp_path):
    pytest.importorskip("datasets")
    trl = pytest.importorskip("trl", minversion = "1.0.0")  # rollout_func without vLLM
    if not hasattr(trl, "DistillationTrainer"):
        pytest.skip("this TRL has no DistillationTrainer")
    pytest.importorskip("trl.experimental.sdft")
    (one,) = _run(tmp_path / "one", "one")
    for name, got in one.items():
        # 4 steps of accumulation 2: no window repeats the one before it.
        rows = got["rows"]
        assert len(rows) == 4 and all(rows) and len({tuple(s) for s in rows}) == 4, (name, rows)
    for layout in ("tp=2", "pp=2"):
        ranks = _run(tmp_path / layout.replace("=", ""), layout)
        for name, want in one.items():
            # Only the last pipeline stage runs a trainer whose loss is its own.
            read = [r[name] for r in ranks if r[name]["rows"]]
            assert read, (layout, name)
            for got in read:
                assert got["rows"] == want["rows"], (layout, name)
                # Both halves of a tensor parallel model must read the same answers in the same order.
                assert got["answers"] == read[0]["answers"], (layout, name)
