# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO under tensor parallel reaches every prompt of an epoch (gloo CPU ranks, dp 1 and 2)."""

import json
import os
import socket
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_prompt_coverage_worker.py"
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("nproc", [2, 4], ids = ["tp2", "dp2_tp2"])
def test_grpo_tensor_parallel_epoch_reaches_every_prompt(tmp_path, nproc):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"real GRPO training needs {name}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
    )
    for key in (
        "UNSLOTH_PP_SIZE",
        "UNSLOTH_CP_SIZE",
        "UNSLOTH_EP_SIZE",
        "UNSLOTH_FSDP2",
        "UNSLOTH_PARALLEL",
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
            str(nproc),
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
    results = [json.loads((tmp_path / f"result_{rank}.json").read_text()) for rank in range(nproc)]
    # tp is the inner mesh dim: ranks 2k and 2k + 1 are the tp pair of dp replica k.
    for dp in range(nproc // 2):
        assert (
            results[2 * dp] == results[2 * dp + 1]
        ), "tp ranks disagree on the prompts they scored"
    replicas = results[::2]
    aligned = [res["1x2"] for res in replicas]
    for res in aligned:
        assert res["error"] is None, res["error"]
        assert all(len(group) == 2 and group[0] == group[1] for group in res["seen"]), res["seen"]
        assert all(g > 0 for g in res["grad_norms"]), res["grad_norms"]
    scored = sorted(group[0] for res in aligned for group in res["seen"])
    assert scored == list(range(8)), [res["seen"] for res in aligned]
    for res in replicas:
        misaligned = res["1x1"]
        assert misaligned["seen"] == [], misaligned
        assert (
            misaligned["error"] is not None and "multiple of num_generations" in misaligned["error"]
        ), misaligned
