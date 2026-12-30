# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""RLOO on two ranks scores the answers of an evaluation without dropout."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).with_name("_rloo_ddp_evaluation_worker.py")


@pytest.mark.skipif(
    sys.platform == "win32",
    reason = "torchrun's rendezvous needs libuv, which Windows torch builds lack",
)
def test_an_evaluation_on_two_ranks_has_no_dropout(tmp_path):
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
    for r in (0, 1):
        found = json.loads((tmp_path / f"rank{r}.json").read_text(encoding = "utf-8"))
        assert found["wrapped"] and found["train"], found
        assert found["evaluate"] == 0, found
        assert found["modes"] == [[True, True, False]] * 2, found


def test_the_model_inside_of_wrappers():
    for package in ("torch", "unsloth_zoo", "trl"):
        pytest.importorskip(package)
    from unsloth.models._utils import _TRAINING_WRAPPERS, without_training_wrappers

    class Wrapped:
        module = "of the model itself"

    model = Wrapped()
    assert without_training_wrappers(model) is model
    for name, attribute in _TRAINING_WRAPPERS.items():
        wrapper = type(name, (), {attribute: model})()
        assert without_training_wrappers(wrapper) is model
        compiled = type("OptimizedModule", (), {"_orig_mod": wrapper})()
        assert without_training_wrappers(compiled) is model
