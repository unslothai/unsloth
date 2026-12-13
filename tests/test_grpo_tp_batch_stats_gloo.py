# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO / RLOO batch statistics under tensor parallel count each shared rollout once (gloo CPU ranks, dp 1 and 2)."""

import json
import statistics
import os
import socket
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_batch_stats_worker.py")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _advantages(
    algo,
    scores,
    generations = 2,
):
    groups = [scores[i : i + generations] for i in range(0, len(scores), generations)]
    if algo == "grpo":
        # scale_rewards = "batch": group mean, std over the whole (deduplicated) batch.
        std = statistics.stdev(scores)
        return [(x - sum(g) / generations) / (std + 1e-4) for g in groups for x in g]
    # RLOO leave-one-out baseline, then normalize_advantages over the whole (deduplicated) batch.
    adv = [x - (sum(g) - x) / (generations - 1) for g in groups for x in g]
    mean, std = sum(adv) / len(adv), statistics.stdev(adv)
    return [(a - mean) / (std + 1e-4) for a in adv]


@pytest.mark.parametrize("nproc", [2, 4], ids = ["tp2", "dp2_tp2"])
def test_grpo_rloo_tensor_parallel_batch_statistics_count_each_rollout_once(tmp_path, nproc):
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
    # tp is the inner mesh dim: ranks 2k and 2k + 1 are the tp pair of dp replica k and share their rollouts.
    for dp in range(nproc // 2):
        assert results[2 * dp] == results[2 * dp + 1], "tp ranks disagree on their rollouts"
    replicas = results[::2]
    for algo in ("grpo", "rloo"):
        steps = len(replicas[0][algo]["steps"])
        assert steps == 2, replicas[0][algo]
        seen = 0
        for step in range(steps):
            draws = [res[algo]["draws"][step] for res in replicas]
            scores = [s for d in draws for s in d["scores"]]
            assert len(set(scores)) == len(scores), scores
            expected = _advantages(algo, scores)
            local = len(draws[0]["scores"])
            for k, res in enumerate(replicas):
                got = res[algo]["steps"][step]["adv"]
                want = expected[k * local : (k + 1) * local]
                assert got == pytest.approx(want, abs = 1e-5), (algo, step, got, want)
            seen += sum(t for d in draws for t in d["tokens"])
            for res in replicas:
                assert res[algo]["steps"][step]["tokens"] == seen, (
                    algo,
                    step,
                    res[algo]["steps"],
                    seen,
                )
