# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""GRPO's gradient pass bypasses DDP.forward, so the trainer must average gradients itself, once, where DDP would."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # spawned ranks inherit sys.path
import _grpo_ddp_worker as worker  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "two gloo ranks over TCP localhost")


def _free_port():
    from tests._rendezvous_port import free_port
    return free_port()


def test_grpo_serializes_split_device_backward_only():
    from unsloth.models.rl import _wrap_grpo_ddp_gradient_sync

    class Trainer:
        def training_step(self, model, x):
            loss = model(x).sum()
            loss.backward()
            return loss.detach()

    _wrap_grpo_ddp_gradient_sync(Trainer)
    trainer = Trainer()
    model = torch.nn.Linear(3, 1, bias = False)
    observed = []
    model.weight.register_hook(
        lambda grad: observed.append(torch.autograd.is_multithreading_enabled())
    )
    x = torch.ones(1, 3)
    with torch.autograd.grad_mode.set_multithreading_enabled(True):
        for devices in ((1, "cuda:1"), ("cpu", 0), (0, torch.device("cuda:1"))):
            model.hf_device_map = dict(enumerate(devices))
            torch.testing.assert_close(trainer.training_step(model, x), model(x).sum())
            assert torch.autograd.is_multithreading_enabled()
        with pytest.raises(RuntimeError):
            trainer.training_step(model, torch.ones(1, 4))
        assert torch.autograd.is_multithreading_enabled()
    assert observed == [True, True, False]
    torch.testing.assert_close(model.weight.grad, 3 * x)


def test_grpo_training_step_averages_gradients_like_ddp():
    import torch.multiprocessing as mp

    # spawn: fork is unsafe once autograd has run in this process.
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target = worker.run_rank, args = (rank, port, queue)) for rank in range(2)]
    for p in procs:
        p.start()
    results = [queue.get(timeout = 900) for _ in procs]
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    for _rank, grads, mean, local in results:
        mean, local = torch.tensor(mean), torch.tensor(local)
        torch.testing.assert_close(torch.tensor(grads["bypass"]), mean, rtol = 1e-6, atol = 1e-7)
        torch.testing.assert_close(torch.tensor(grads["oversized"]), mean, rtol = 1e-6, atol = 1e-7)
        torch.testing.assert_close(torch.tensor(grads["through_ddp"]), mean, rtol = 1e-6, atol = 1e-7)
        torch.testing.assert_close(torch.tensor(grads["no_sync"]), local)
