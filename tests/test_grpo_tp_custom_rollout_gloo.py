# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_custom_rollout_worker.py"
)


def _run(tmp_path, tp):
    from tests._rendezvous_port import free_port

    env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1")
    env["UNSLOTH_COMPILE_LOCATION"] = str(tmp_path / f"c{tp}")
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
    out = tmp_path / f"tp{tp}"
    out.mkdir()
    if tp > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--nproc-per-node", str(tp)]
        cmd += ["--master-port", str(free_port())]
    else:
        cmd = [sys.executable]
    proc = subprocess.run(
        cmd + [WORKER, str(out), ROOT, str(tp)],
        env = env,
        cwd = str(out),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]
    return [
        json.loads((out / f"result_{tp}_{rank}.json").read_text(encoding = "utf-8"))
        for rank in range(tp)
    ]


def test_grpo_tensor_parallel_custom_rollout_matches_single_process(tmp_path):
    for name in ("datasets", "torch"):
        pytest.importorskip(name, reason = f"real GRPO training needs {name}")
    # Only TRL 1.0+ calls rollout_func outside vLLM.
    pytest.importorskip("trl", minversion = "1.0.0")
    (single,) = _run(tmp_path, 1)
    a, b = _run(tmp_path, 2)
    # TRL counts each tp rank as a data rank.
    seen = sorted({p for event in single["rewards"] for p in event["pid"]})
    assert seen == list(range(8)), single["rewards"]
    for rank in (a, b):
        assert sorted({p for e in rank["rewards"] for p in e["pid"]}) == seen, rank["rewards"]
        assert rank["steps"] == single["steps"] > 0, (rank["info"], single["info"])
        assert rank["rewards"] == single["rewards"]
        assert len(rank["grads"]) == len(single["grads"])
        for got, want in zip(rank["grads"], single["grads"]):
            assert len(got) == len(want)
            assert max(abs(x - y) for x, y in zip(got, want)) < 1e-5
        assert len(rank["weights"]) == len(single["weights"])
        assert max(abs(x - y) for x, y in zip(rank["weights"], single["weights"])) < 1e-5
    if "tools" in single:  # both processes read the answers of the first one's tools
        for rank in (a, b):
            assert rank["tools"] == single["tools"], rank["tools"]
        assert single["tools"][0] == ["answer of rank 0", "{'error': 'down'}"], single["tools"]
        assert single["tools"][2][0].endswith("answer of rank 0")
