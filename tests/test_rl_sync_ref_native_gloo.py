# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""TRL sync_ref_model with native tensor parallel / FSDP2 full fine-tuning: the dense reference is mixed
with the whole (gathered, unpacked) policy instead of failing on a dense + DTensor in-place add."""

import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rl_sync_ref_native_worker.py")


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
@pytest.mark.parametrize(
    "mode, arch, trainer",
    [
        ("tp", "Phi3", "dpo"),  # fused qkv_proj / gate_up_proj: packed tensor parallel layouts
        ("tp", "Qwen3", "grpo"),
        ("fsdp2", "Qwen3Tied", "dpo"),
    ],
)
def test_sync_ref_model_native_parallel_full_finetuning(tmp_path, mode, arch, trainer):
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
        "UNSLOTH_TP_SIZE",
        "UNSLOTH_FSDP2",
        "UNSLOTH_FSDP2_SHARD_REF",
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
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
    env["UNSLOTH_TP_SIZE" if mode == "tp" else "UNSLOTH_FSDP2"] = "2" if mode == "tp" else "1"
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
            arch,
            trainer,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    results = [json.loads((tmp_path / f"result_{rank}.json").read_text()) for rank in range(2)]
    result = results[0]
    if result["device_type"] != "cpu":
        pytest.skip(reason = f"needs the CPU backend; this host selected {result['device_type']}")
    for r in results:
        assert r["error"] is None, r["error"]
        assert r["sharded"] > 0 and r["initial"], r
        if arch == "Phi3":
            assert r["packed"] > 0 and r["naive"] > 0, r
        assert [c["step"] for c in r["checks"]] == [1, 2], r["checks"]
        for check in r["checks"]:
            assert check["exact"] and check["close"] and check["moved"] > 0, check
    # Every rank holds the same replicated reference.
    assert results[0]["digest"] == results[1]["digest"], results
