# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import json
import statistics
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_batch_stats_worker.py")


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _advantages(
    algo,
    scores,
    generations = 2,
):
    groups = [scores[i : i + generations] for i in range(0, len(scores), generations)]
    if algo == "grpo":
        std = statistics.stdev(scores)
        return [(x - sum(g) / generations) / (std + 1e-4) for g in groups for x in g]
    adv = [x - (sum(g) - x) / (generations - 1) for g in groups for x in g]
    mean, std = sum(adv) / len(adv), statistics.stdev(adv)
    return [(a - mean) / (std + 1e-4) for a in adv]


@pytest.mark.parametrize(
    "nproc, peer_rewards_differ, explicit, custom, pp",
    [
        (2, False, False, False, 1),
        (4, False, False, False, 1),
        (2, True, False, False, 1),
        (4, True, False, False, 2),
        (2, False, True, False, 1),
        (2, False, False, True, 1),
        (4, False, False, True, 2),
    ],
    ids = [
        "tp2",
        "dp2_tp2",
        "tp2_peer_rewards_differ",
        "pp2_tp2_peer_rewards_differ",
        "tp2_explicit_batch",
        "tp2_custom",
        "pp2_tp2_custom",
    ],
)
def test_grpo_rloo_tensor_parallel_batch_statistics_count_each_rollout_once(
    tmp_path, nproc, peer_rewards_differ, explicit, custom, pp
):
    if custom:
        # Earlier releases can restrict rollout_func to vLLM or pass different arguments.
        pytest.importorskip("trl", minversion = "1.20.0")
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"real GRPO training needs {name}")
    if pp > 1:
        pytest.importorskip("torch", minversion = "2.10")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        OMP_NUM_THREADS = "1",
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "c"),
        UNSLOTH_TEST_PEER_REWARDS_DIFFER = "1" if peer_rewards_differ else "0",
        UNSLOTH_TEST_EXPLICIT_GENERATION_BATCH = "1" if explicit else "0",
        UNSLOTH_TEST_CUSTOM_ROLLOUT = "1" if custom else "0",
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
    if pp > 1:
        env["UNSLOTH_PP_SIZE"] = str(pp)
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
    results = [
        json.loads((tmp_path / f"result_{rank}.json").read_text(encoding = "utf-8"))
        for rank in range(nproc)
    ][-nproc // pp :]  # the last pipeline stage runs the trainer
    # tp is the inner mesh dim: ranks 2k and 2k + 1 are the tp pair of dp replica k.
    for dp in range(len(results) // 2):
        a, b = results[2 * dp], results[2 * dp + 1]
        if peer_rewards_differ:
            assert [a[k]["steps"] for k in a] == [b[k]["steps"] for k in b], (a, b)
            assert [a[k]["trained"] for k in a] == [
                b[k]["trained"] for k in b
            ], "peers train other rows"
            assert all(a[k]["trained"] for k in a)
        else:
            assert a == b, "tp ranks disagree on their rollouts"
    replicas = results[::2]
    for algo in ("grpo", "rloo"):
        steps = len(replicas[0][algo]["steps"])
        assert steps == (1 if explicit else 2), replicas[0][algo]
        seen = 0
        for step in range(steps):
            draws = [res[algo]["draws"][step] for res in replicas]
            scores = [s for d in draws for s in d["scores"]]
            if explicit:
                assert len(scores) == 4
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
