# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel peers read the same rows: Trainer's input token counter and total batch size count each
data-parallel batch once (gloo CPU ranks, tp2 and dp2 x tp2)."""

import json
import os
import socket
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tp_tokens_seen_worker.py")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("nproc", [2, 4], ids = ["tp2", "dp2_tp2"])
def test_tp_input_tokens_seen_counts_each_batch_once(tmp_path, nproc):
    for name in ("datasets", "torch"):
        pytest.importorskip(name, reason = f"real training needs {name}")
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
    dp = nproc // 2
    for rank in range(nproc):
        result = json.loads((tmp_path / f"result_{rank}.json").read_text())
        for mode, per_row in (("all", 8), ("non_padding", 6)):
            r = result[mode]
            per_step = 2 * 2 * dp * per_row
            # batch 2 x accumulation 2 rows per dp replica per optimizer step
            want = dict(r, total_batch = 2 * 2 * dp)
            if r["tracker"]:  # transformers 4.x counts inline in the training loop
                want["seen"] = [per_step, 2 * per_step]
            assert r == want, mode
