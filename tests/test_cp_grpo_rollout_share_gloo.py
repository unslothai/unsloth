# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO context parallelism (cp = 2, CPU gloo, compiled UnslothGRPOTrainer) with a reward that differs per rank.

Both peers must train on the same advantages, and the rollout statistics must count each row once: one copy
of the rewards in the batch std, one count of the tokens seen, and one data parallel replica in the total
train batch size. per_device_train_batch_size 2 is one generation group (the root generates for its peer);
4 is two groups (each peer generates its own share)."""

import json
import os
import statistics
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cp_grpo_rollout_worker.py")


def _trl_has_split_generate():
    # The same probe unsloth/context_parallel.py uses to refuse GRPO context parallelism below TRL 0.24.
    from trl import GRPOTrainer
    return hasattr(GRPOTrainer, "_generate")


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def _run_worker(
    tmp_path,
    per_device,
    *extra,
    env_extra = None,
):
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
        "UNSLOTH_CP_SPLIT_GENERATION",
        "UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY",
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
    ):
        env.pop(key, None)
    env.update(env_extra or {})
    return subprocess.run(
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
            str(per_device),
            *extra,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )


@pytest.mark.parametrize("per_device", [2, 4], ids = ["root_generates", "split_generation"])
def test_cp_grpo_peers_share_rollouts_and_count_them_once(tmp_path, per_device):
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"real GRPO training needs {name}")
    proc = _run_worker(tmp_path, per_device)
    full_output = proc.stdout + proc.stderr
    output = full_output[-6000:]
    if not _trl_has_split_generate():
        # Below TRL 0.24 (the floor pin is 0.22.2) GRPOTrainer has no `_generate`, so context parallelism
        # refuses up front instead of training on rollouts it cannot share. Hold it to that refusal.
        assert proc.returncode != 0, output
        assert "GRPO context parallelism needs TRL >= 0.24" in full_output, output
        return
    assert proc.returncode == 0, output
    a, b = (
        json.loads((tmp_path / f"result_{rank}.json").read_text(encoding = "utf-8"))
        for rank in range(2)
    )
    assert len(a["steps"]) == len(b["steps"]) == 2 and len(a["trained"]) == 2, (a, b)
    # The judge really differs per peer, so a peer scoring its own copy would get other advantages.
    assert a["draws"][0]["scores"] != b["draws"][0]["scores"]
    failures = []
    if [s["adv"] for s in a["trained"]] != [s["adv"] for s in b["trained"]]:
        failures.append(("trained advantages differ across peers", a["trained"], b["trained"]))
    if [s["loss"] for s in a["trained"]] != [s["loss"] for s in b["trained"]]:
        failures.append(("losses differ across peers", a["trained"], b["trained"]))
    if [s["scored_adv"] for s in a["steps"]] != [s["scored_adv"] for s in b["steps"]]:
        failures.append(("scored advantages differ across peers", a["steps"], b["steps"]))
    seen = 0
    for step, (draw, sa, sb) in enumerate(zip(a["draws"], a["steps"], b["steps"])):
        assert len(draw["scores"]) == per_device
        want_std = statistics.stdev(draw["scores"])  # the group root's rewards, once
        for peer, got in (("rank 0", sa), ("rank 1", sb)):
            if got["reward_func_std"] != pytest.approx(want_std, rel = 1e-5):
                failures.append(
                    ("rewards/reward/std", step, peer, got["reward_func_std"], want_std)
                )
        seen += sum(draw["tokens"])
        for peer, got in (("rank 0", sa), ("rank 1", sb)):
            if got["tokens_seen"] != seen:
                failures.append(("num_input_tokens_seen", step, peer, got["tokens_seen"], seen))
    for peer, got in (("rank 0", a), ("rank 1", b)):
        # One data parallel replica: per device batch x accumulation 1 x dp 1.
        if got["total_batch"] != per_device:
            failures.append(("get_total_train_batch_size", peer, got["total_batch"], per_device))
    assert not failures, failures


def test_cp_grpo_num_iterations_keeps_the_stored_old_logps(tmp_path):
    """num_iterations = 2 reuses the first pass's logprobs as pi_old. The peers' batch is the root's broadcast
    copy, so the stored logprobs (and their EOS layout flags, pad == eos here) must land in TRL's buffered batch,
    else the second pass finds them gone. Same losses as scoring pi_old separately."""
    for name in ("trl", "datasets", "torch"):
        pytest.importorskip(name, reason = f"real GRPO training needs {name}")
    if not _trl_has_split_generate():
        pytest.skip("GRPO context parallelism needs TRL >= 0.24")
    runs = {}
    for arm, env_extra in (
        ("stored", {}),
        ("separate", {"UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY": "0"}),
    ):
        out = tmp_path / arm
        out.mkdir()
        proc = _run_worker(out, 2, "2", env_extra = env_extra)
        assert proc.returncode == 0, (arm, (proc.stdout + proc.stderr)[-6000:])
        runs[arm] = [
            json.loads((out / f"result_{rank}.json").read_text(encoding = "utf-8"))
            for rank in range(2)
        ]
    for rank in range(2):
        stored, separate = runs["stored"][rank], runs["separate"][rank]
        assert stored["old_logps_stored"] == 1, stored
        assert [t["had_old"] for t in stored["trained"]] == [False, True], stored["trained"]
        assert [t["loss"] for t in stored["trained"]] == pytest.approx(
            [t["loss"] for t in separate["trained"]],
            rel = 1e-5,
            abs = 1e-7,
        ), (stored["trained"], separate["trained"])
