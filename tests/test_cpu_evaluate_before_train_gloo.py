# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend, two ranks: trainer.evaluate() before trainer.train() still averages the gradients."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).with_name("_cpu_evaluate_before_train_worker.py")
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"
)


@pytest.mark.parametrize("name", ["Trainer", "SFT", "DPO", "GRPO"])
def test_an_evaluation_before_training_keeps_ddp(tmp_path, name):
    for package in ("torch", "transformers", "trl", "peft", "datasets"):
        pytest.importorskip(package)
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_", "ACCELERATE_"))}
    env.update(
        UNSLOTH_FORCE_CPU = "1",
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        PYTHONPATH = os.pathsep.join([str(WORKER.parents[1]), env.get("PYTHONPATH", "")]),
    )
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2"]
    command += ["--master-port", str(free_port()), str(WORKER), str(tmp_path), name]
    proc = subprocess.run(
        command, env = env, cwd = tmp_path, capture_output = True, text = True, timeout = 900
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    ranks = [json.loads((tmp_path / f"rank{r}.json").read_text(encoding = "utf-8")) for r in (0, 1)]
    alone = ranks[0]["train"]
    for case, got in ranks[0].items():
        assert got["ddp"] and all(got["ddp"]), f"{case}: trained without DDP"
        assert got["weights"] == ranks[1][case]["weights"], f"{case}: the ranks differ"
        assert got["weights"] == alone["weights"], f"{case}: not the weights of train() alone"
