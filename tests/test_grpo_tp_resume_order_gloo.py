# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallel GRPO resumed after a completed epoch replays that epoch's prompt order.

TRL's RepeatSampler draws one randperm per epoch from a private seeded generator and has no set_epoch. The
Trainer skips whole epochs on resume and restores only the global RNG, so the resumed epoch drew the first
permutation again: prompts trained twice, others never reached (the tp ranks agree, so the peer check passes).
Under tensor parallel the sampler gets a set_epoch that keeps TRL's uninterrupted order and redraws the skipped
permutations on a jump."""

import importlib.util
import json
import os
import socket
import subprocess
import sys

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_grpo_tp_resume_order_worker.py")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _torchrun(tmp_path, *extra):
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
            "2",
            "--master-port",
            str(_free_port()),
            WORKER,
            str(tmp_path),
            ROOT,
            *extra,
        ],
        env = env,
        cwd = str(tmp_path),
        capture_output = True,
        text = True,
        timeout = 900,
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)[-6000:]


def test_grpo_tensor_parallel_resume_after_an_epoch_keeps_the_prompt_order(tmp_path):
    for name in ("trl", "datasets"):
        if importlib.util.find_spec(name) is None:
            pytest.skip(reason = f"{name} is not installed: the GRPO worker needs it")
    _torchrun(tmp_path)
    _torchrun(tmp_path, str(tmp_path / "full" / "checkpoint-10"))
    for rank in range(2):
        full = json.loads((tmp_path / f"full_{rank}.json").read_text())
        resumed = json.loads((tmp_path / f"resumed_{rank}.json").read_text())
        assert full["step"] == resumed["step"] == 16
        # 8 prompts, one per step: steps 11-16 are the last 6 of the second epoch.
        assert sorted(full["seen"][:8]) == sorted(full["seen"][8:]) == list(range(8)), full["seen"]
        assert resumed["seen"] == full["seen"][10:], (rank, resumed["seen"], full["seen"])


def test_repeat_sampler_set_epoch_keeps_the_uninterrupted_order():
    trl_utils = pytest.importorskip("trl.trainer.utils")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_tp_native_oracle import tpn

    def sampler():
        return trl_utils.RepeatSampler(
            list(range(8)),
            mini_repeat_count = 2,
            batch_size = 1,
            repeat_count = 1,
            shuffle = True,
            seed = 321,
        )

    plain = sampler()
    expected = [list(plain) for _ in range(4)]  # TRL's own order: one draw per epoch
    args = type("Args", (), {"seed": 321, "data_seed": None})()
    fixed = tpn._tp_fix_train_sampler(sampler(), args, 1, 0)
    assert hasattr(fixed, "set_epoch")
    got = []
    for epoch in range(4):
        fixed.set_epoch(epoch)
        fixed.set_epoch(epoch)  # the Trainer and Accelerate both call it
        got.append(list(fixed))
    assert got == expected
    for epoch in range(1, 4):
        resumed = tpn._tp_fix_train_sampler(sampler(), args, 1, 0)
        resumed.set_epoch(epoch)
        assert list(resumed) == expected[epoch], epoch
    # dp x tp keeps its own path, and an unshuffled sampler needs nothing.
    assert not hasattr(tpn._tp_fix_train_sampler(sampler(), args, 2, 0), "set_epoch")
    unshuffled = trl_utils.RepeatSampler(
        list(range(8)), mini_repeat_count = 2, batch_size = 1, shuffle = False
    )
    assert not hasattr(tpn._tp_fix_train_sampler(unshuffled, args, 1, 0), "set_epoch")
