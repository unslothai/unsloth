# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The sharded FSDP2 layout's explicit prefetch (current-stream gathers when the untied frozen embeddings stay
whole) runs two units ahead / behind by default; UNSLOTH_FSDP2_PREFETCH_FWD / _BWD override it (1 = one ahead)."""

from __future__ import annotations

import ast
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.join(HERE, "..", "unsloth", "models", "fsdp2_perf.py")
NATIVE = os.path.join(HERE, "..", "unsloth", "models", "fsdp2_native.py")

_spec = importlib.util.spec_from_file_location("_fsdp2_perf_prefetch_depth", PERF)
fsdp2_perf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fsdp2_perf)


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for key in ("UNSLOTH_FSDP2_PREFETCH_FWD", "UNSLOTH_FSDP2_PREFETCH_BWD"):
        monkeypatch.delenv(key, raising = False)


def test_sharded_prefetch_defaults_to_two_ahead_and_behind():
    assert fsdp2_perf.sharded_prefetch_depths() == (2, 2)


def test_sharded_prefetch_depths_follow_the_env(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FSDP2_PREFETCH_FWD", "1")
    monkeypatch.setenv("UNSLOTH_FSDP2_PREFETCH_BWD", "3")
    assert fsdp2_perf.sharded_prefetch_depths() == (1, 3)
    monkeypatch.setenv("UNSLOTH_FSDP2_PREFETCH_FWD", "0")  # never below one
    monkeypatch.setenv("UNSLOTH_FSDP2_PREFETCH_BWD", "two")  # unreadable: the default
    assert fsdp2_perf.sharded_prefetch_depths() == (1, 2)


class _Unit(torch.nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        self.ahead = []
        self.behind = []

    def set_modules_to_forward_prefetch(self, modules):
        self.ahead = [m.i for m in modules]

    def set_modules_to_backward_prefetch(self, modules):
        self.behind = [m.i for m in modules]


def test_depth_two_prefetches_the_next_two_and_previous_two_units():
    units = [_Unit(i) for i in range(5)]
    fsdp2_perf.apply_fsdp2_prefetch(units, *fsdp2_perf.sharded_prefetch_depths())
    assert [u.ahead for u in units] == [[1, 2], [2, 3], [3, 4], [4], []]
    assert [u.behind for u in units] == [[], [0], [1, 0], [2, 1], [3, 2]]


def test_the_sharded_current_stream_branch_uses_the_sharded_depths():
    """shard_model's _set_unshard_async_op(True) branch takes its depths from sharded_prefetch_depths() (the
    merge base hard-coded one ahead / behind there)."""
    tree = ast.parse(open(NATIVE, encoding = "utf-8").read())
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "_set_unshard_async_op" in ast.unparse(node.test):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and ast.unparse(sub.func).endswith(
                    "apply_fsdp2_prefetch"
                ):
                    calls.append(sub)
                if isinstance(sub, ast.Call) and ast.unparse(sub.func).endswith(
                    "sharded_prefetch_depths"
                ):
                    calls.append("depths")
    assert "depths" in calls, "the async-op branch does not read sharded_prefetch_depths()"
    for call in calls:
        if call == "depths":
            continue
        for kw in call.keywords:
            assert not isinstance(kw.value, ast.Constant), ast.unparse(call)
