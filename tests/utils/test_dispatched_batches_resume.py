# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""With `dispatch_batches = True` a resumed run read rows again that it had trained before."""

import os
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))


@pytest.mark.parametrize("processes", [1, 2])
def test_a_resumed_run_reads_the_rows_that_are_left(tmp_path, processes):
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE", "LOCAL_RANK")}
    env.update(CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1")
    env["PYTHONPATH"] = os.pathsep.join([_ROOT, env.get("PYTHONPATH", "")])
    launcher = ["torch.distributed.run", "--nproc-per-node", str(processes)]
    done = subprocess.run(
        [sys.executable, "-m", *launcher, "--master-port", str(free_port())]
        + [os.path.join(_HERE, "_dispatched_resume_worker.py")],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
        timeout = 600,
    )
    output = done.stdout + done.stderr
    assert done.returncode == 0 and output.count("RESUMED") == processes, output[-4000:]
