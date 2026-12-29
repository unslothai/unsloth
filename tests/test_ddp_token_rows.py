# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Two ranks train a LoRA together with rows of the token table, also on batches without these tokens."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).with_name("_ddp_token_rows_worker.py")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason = "torchrun's rendezvous needs libuv, which Windows torch builds lack",
)
def test_token_rows_train_on_two_ranks(tmp_path):
    for package in ("torch", "trl", "peft", "datasets"):
        pytest.importorskip(package)
    from tests._rendezvous_port import free_port

    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_FSDP2", "ACCELERATE_"))
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(WORKER.parents[1]), env.get("PYTHONPATH", "")]),
    )
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2"]
    command += ["--master-port", str(free_port()), str(WORKER), str(tmp_path)]
    proc = subprocess.run(
        command, env = env, cwd = tmp_path, capture_output = True, text = True, timeout = 900
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    first, second = (
        json.loads((tmp_path / f"rank{r}.json").read_text(encoding = "utf-8")) for r in (0, 1)
    )
    assert first["wrapped"] and second["wrapped"]
    assert first["weights"] == second["weights"]
    for part in ("lora_B", "trainable_tokens_delta"):
        assert any(part in name for name in first["trained"]), first["trained"]
