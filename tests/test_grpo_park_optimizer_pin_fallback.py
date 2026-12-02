# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""Rollout optimizer parking falls back to pageable host buffers when pinning fails, and does not pin
at all under UNSLOTH_DISABLE_PINNED_MEMORY=1, like the other host-offload paths."""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _rl_source import SOURCE_PATH  # noqa: E402
from test_grpo_park_optimizer_during_rollout import (  # noqa: E402
    _load,
    _snapshot,
    _trainer_after_one_step,
)


def test_source_is_this_tree():
    assert str(SOURCE_PATH.resolve()).startswith(os.path.realpath(os.getcwd()) + os.sep)


def _park(monkeypatch, pin_fails, env):
    fns, _ = _load()
    namespace = fns["_park_optimizer_to_host"].__globals__
    requested = []

    def empty_like(
        tensor,
        pin_memory = False,
        **kwargs,
    ):
        requested.append(pin_memory)
        if pin_memory and pin_fails:
            raise RuntimeError("CUDA error: out of memory (pinned host allocation)")
        return torch.empty_like(tensor, **kwargs)

    monkeypatch.setattr(namespace["torch"], "empty_like", empty_like)
    if env is None:
        monkeypatch.delenv("UNSLOTH_DISABLE_PINNED_MEMORY", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", env)
    trainer, model, optimizer = _trainer_after_one_step()
    before = _snapshot(optimizer, model)
    record = fns["_park_optimizer_to_host"](trainer)
    assert record is not None
    fns["_restore_optimizer_from_host"](record)
    state_before, grads_before = before
    for p, s in optimizer.state.items():
        for k, v in s.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, state_before[(id(p), k)])
    for p in model.parameters():
        assert torch.equal(p.grad, grads_before[id(p)])
    return requested


def test_pin_failure_falls_back_to_pageable(monkeypatch):
    requested = _park(monkeypatch, pin_fails = True, env = None)
    # One failed pin attempt, then pageable buffers for the rest.
    assert requested[0] is True and requested.count(True) == 1
    assert len(requested) > 2


def test_disable_pinned_memory_env_is_honoured(monkeypatch):
    requested = _park(monkeypatch, pin_fails = False, env = "1")
    assert requested and not any(requested)


def test_pins_by_default(monkeypatch):
    requested = _park(monkeypatch, pin_fails = False, env = None)
    assert requested and all(requested)
