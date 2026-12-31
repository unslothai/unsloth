# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import subprocess
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(ROOT, "tests", "_pp_deepseek_v41_worker.py")
pytestmark = [
    pytest.mark.timeout(900),
    pytest.mark.skipif(sys.platform == "win32", reason = "torchrun needs libuv, absent on Windows"),
]


def _run(out, world):
    from tests._rendezvous_port import free_port

    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_")}
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    env.update(
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_FORCE_CPU = "1",
        UNSLOTH_IS_PRESENT = "1",
        UNSLOTH_COMPILE_LOCATION = str(out / f"compiled_{world}"),
    )
    command = [sys.executable]
    if world > 1:
        env["UNSLOTH_PARALLEL"] = f"pp={world}"
        command += ["-m", "torch.distributed.run", f"--nproc_per_node={world}"]
        command += [f"--master_port={free_port()}"]
    done = subprocess.run(
        [*command, WORKER, str(out), ROOT],
        env = env,
        cwd = out,
        capture_output = True,
        text = True,
        timeout = 800,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-6000:]
    return [
        torch.load(out / f"{world}_{rank}.pt", weights_only = False, map_location = "cpu")
        for rank in range(world)
    ]


def test_two_stages_evaluate_and_generate_as_one_process(tmp_path):
    pytest.importorskip("torch.distributed.pipelining")
    pytest.importorskip("trl")
    (one,) = _run(tmp_path, 1)
    stages = _run(tmp_path, 2)
    for stage in stages:
        for key in ("losses", "eval_losses"):  # an evaluation follows every training step
            assert len(one[key]) == 2
            assert stage[key] == pytest.approx(one[key], abs = 1e-5), key
        for key in ("plain", "left", "left_states"):
            torch.testing.assert_close(stage[key][0], one[key][0], rtol = 0, atol = 1e-5)
        for key in ("generated", "again", "uncached"):
            assert stage[key][0].tolist() == one["generated"][0].tolist(), key
        assert stage["broken_off"][0] and stage["held"] == 0
        assert not stage["stage_past"] and not stage["stage_past_after_error"]
    ran = {key: stages[1][key][1] for key in ("plain", "left", "generated", "again", "uncached")}
    assert ran["plain"]["relayouts"] == 0 and ran["left"]["relayouts"] == 1, ran
    for key in ("generated", "again"):
        assert (ran[key]["decode_steps"], ran[key]["relayouts"]) == (8, 0), ran
    assert (ran["uncached"]["decode_steps"], ran["uncached"]["relayouts"]) == (0, 9), ran
    assert "inside a layer" in stages[1]["error"]
