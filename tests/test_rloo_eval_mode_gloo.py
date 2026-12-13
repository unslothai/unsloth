# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import socket
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_rloo_eval_mode_worker.py")
EVAL_PIDS = [20, 21, 22, 23]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("nproc", [1, 2], ids = ["single", "tp2"])
def test_rloo_evaluation_stays_out_of_training_buffer(tmp_path, nproc):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"real RLOO training needs {name}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
    )
    for key in (
        "UNSLOTH_TP_SIZE",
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
    for rank in range(nproc):
        result = json.loads((tmp_path / f"result_{rank}.json").read_text())
        train_pids = sorted(
            {p for in_eval, pids, _ in result["scored"] if not in_eval for p in pids}
        )
        eval_calls = [pids for in_eval, pids, _ in result["scored"] if in_eval]
        # Rollouts are scored in the caller's mode: eval scoring must not run in train mode.
        assert all(training != in_eval for in_eval, _, training in result["scored"]), result[
            "scored"
        ]
        assert not set(train_pids) & set(EVAL_PIDS), result["scored"]
        scored = sorted(p for pids in eval_calls for p in pids)
        assert scored == sorted(EVAL_PIDS * 2 * 2), result["scored"]
        # Eval leaves trainer._step and the rollout buffer unchanged.
        marks = result["marks"]
        for prev, cur in zip(marks, marks[1:]):
            if cur[0] == "eval":
                assert prev[0] == "step" and cur[2:] == prev[2:], marks
        assert len(result["eval_logs"]) == 2, result["eval_logs"]
