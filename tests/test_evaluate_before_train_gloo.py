# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""trainer.evaluate() before the first trainer.train() on two ranks: training still averages the gradients."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).with_name("_evaluate_before_train_worker.py")


@pytest.mark.parametrize("name", ["SFT", "GRPO"])
def test_an_evaluation_before_training_changes_nothing(tmp_path, name):
    for package in ("torch", "trl", "peft", "datasets"):
        pytest.importorskip(package)
    from tests._rendezvous_port import free_port

    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("UNSLOTH_FSDP2", "ACCELERATE_"))
    }
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_DISABLE = "0",
        TORCHDYNAMO_DISABLE = "0",
        TORCH_COMPILE_DISABLE = "0",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        PYTHONPATH = os.pathsep.join([str(WORKER.parents[1]), env.get("PYTHONPATH", "")]),
    )
    command = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", "2"]
    command += ["--master-port", str(free_port()), str(WORKER), str(tmp_path), name]
    proc = subprocess.run(
        command, env = env, cwd = tmp_path, capture_output = True, text = True, timeout = 900
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    ranks = [json.loads((tmp_path / f"rank{r}.json").read_text(encoding = "utf-8")) for r in (0, 1)]
    same = dict(
        evaluate_train = "train",
        eval_on_start = "train",
        other_trainer = "train",
        predict_train = "train",
        compile_evaluate_train = "train",
        train_evaluate_train = "train_train",
        evaluate_train_train = "train_train",
        bf16_evaluate_train = "bf16",
        bf16_own_forward = "bf16",
    )
    if name == "GRPO":
        del same["eval_on_start"]  # its answers take the random numbers of the first step
    faults = []
    for case, got in ranks[0].items():
        if not all(got["ddp"]):
            faults.append(f"{case}: trained without DDP")
        if got["weights"] != ranks[1][case]["weights"]:
            faults.append(f"{case}: the ranks have different weights")
        want = ranks[0][same.get(case, case)]
        if got["weights"] != want["weights"]:
            faults.append(f"{case}: not the weights of {same[case]}")
        if (got["depth"], got["prepared"]) != (
            want["depth"],
            want["prepared"],
        ) and case != "compile_evaluate_train":
            faults.append(
                f"{case}: prepared twice {got['depth'], got['prepared']}, not {want['depth'], want['prepared']}"
            )
    assert (ranks[0]["train"]["depth"], ranks[0]["bf16"]["depth"]) == (0, 1)
    assert ranks[0]["train"]["weights"] != ranks[0]["train_train"]["weights"]
    assert not faults, "\n".join(faults)
