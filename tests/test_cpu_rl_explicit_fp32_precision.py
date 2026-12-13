# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU backend: dtype = torch.float32 asked explicitly keeps the generated RL trainers in float32.

The CPU loader never recorded the request, so with fp16 = bf16 = False the generated GRPO / RLOO trainers (CPU
tensor parallel, gloo ranks) took the "no bfloat16" branch and switched on float16 autocast plus a sharded
gradient scaler, which skips the optimizer step whenever a float16 gradient overflows."""

import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cpu_rl_explicit_fp32_worker.py")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _zoo_has_cpu_backend():
    spec = importlib.util.find_spec("unsloth_zoo")
    locations = (
        list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []
    )
    return any((Path(p) / "cpu" / "loader.py").is_file() for p in locations)


@pytest.mark.skipif(not _zoo_has_cpu_backend(), reason = "unsloth_zoo without the CPU backend")
def test_cpu_tensor_parallel_explicit_float32_keeps_rl_trainers_in_float32(tmp_path):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"the generated RL trainers need {name}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        UNSLOTH_NO_LOCAL_GPU = "1",
        OMP_NUM_THREADS = "1",
        HF_HUB_OFFLINE = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
    )
    for key in (
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_FSDP2",
        "UNSLOTH_PARALLEL",
        "UNSLOTH_MIXED_PRECISION",
        "ACCELERATE_MIXED_PRECISION",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc-per-node",
            "2",
            "--master-port",
            str(_free_port()),
            WORKER,
            str(tmp_path),
            ROOT,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    results = [json.loads((tmp_path / f"result_{rank}.json").read_text()) for rank in range(2)]
    assert results[0] == results[1], results
    result = results[0]
    if result["device_type"] != "cpu":
        pytest.skip(reason = f"needs the CPU backend; this host selected {result['device_type']}")
    marks = result["marks"]
    for label in ("positional", "keyword", "torch_dtype", "string"):
        assert marks[label] is True, marks
    # Automatic and bfloat16 loads are no float32 request: their precision choice is unchanged.
    assert marks["auto"] is None and marks["bfloat16"] is None, marks
    for name in ("grpo", "rloo"):
        trainer = result[name]
        assert trainer["tensor_parallel"], trainer
        assert (trainer["fp16"], trainer["bf16"], trainer["mixed_precision"]) == (
            False,
            False,
            "no",
        ), (name, trainer)
        assert trainer["scaler"] == "NoneType", (name, trainer)
