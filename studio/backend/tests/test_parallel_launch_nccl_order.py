# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Studio rank joins its NCCL group the way Core does: NCCL defaults set and its own GPU current (and bound
on the torch versions Core binds) before init_process_group. No GPU needed: CUDA and the group are faked."""

from __future__ import annotations

import io
import json
import os
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
dist = pytest.importorskip("torch.distributed")
if not dist.is_available():
    pytest.skip("torch.distributed unavailable", allow_module_level = True)

from core.training import parallel_launch


class _Exit(Exception):
    pass


def _fake_cuda(monkeypatch, calls):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda, "set_device", lambda d: calls.append(("set_device", torch.device(d)))
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _init(*args, **kwargs):
        calls.append(
            (
                "init_process_group",
                kwargs.get("backend", args[0] if args else None),
                kwargs.get("device_id"),
                os.environ.get("NCCL_COMM_SPLIT_SHARE_RESOURCES"),
            )
        )

    monkeypatch.setattr(dist, "init_process_group", _init)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)


@pytest.mark.parametrize("version, bound", [("2.10.0+cu128", True), ("2.7.1", False)])
def test_child_rank_sets_its_gpu_and_nccl_defaults_before_joining(monkeypatch, version, bound):
    calls = []
    _fake_cuda(monkeypatch, calls)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.delenv("NCCL_COMM_SPLIT_SHARE_RESOURCES", raising = False)
    monkeypatch.delenv("UNSLOTH_PG_DEVICE_ID", raising = False)
    monkeypatch.setenv(parallel_launch.CHILD_ENV, "1")
    monkeypatch.setenv("UNSLOTH_STUDIO_PARALLEL_WORLD", "2")
    monkeypatch.setenv("UNSLOTH_STUDIO_PARALLEL_PARENT", "0")
    monkeypatch.setattr(dist, "TCPStore", lambda *a, **k: object())
    payload = {"config": {}, "account": None, "port": 1, "backend": "nccl"}
    monkeypatch.setattr(
        sys, "stdin", SimpleNamespace(buffer = io.BytesIO(json.dumps(payload).encode()))
    )

    def _exit(code):
        raise _Exit(code)

    monkeypatch.setattr(parallel_launch.os, "_exit", _exit)
    import utils.process_lifetime as lifetime

    monkeypatch.setattr(lifetime, "bind_current_process_to_parent_lifetime", lambda: None)

    def target(**kwargs):
        calls.append(("train",))

    with pytest.raises(_Exit):
        parallel_launch.rank_main(target)

    names = [c[0] for c in calls]
    assert names == ["set_device", "init_process_group", "train"], calls
    assert calls[0][1] == torch.device("cuda", 1)
    _, backend, device_id, share = calls[1]
    assert backend == "nccl"
    assert share == "1"  # NCCL reads it when the default communicator is made
    assert device_id == (torch.device("cuda", 1) if bound else None)


def test_gloo_rank_touches_no_gpu(monkeypatch):
    calls = []
    _fake_cuda(monkeypatch, calls)
    parallel_launch._init_group("gloo", object(), 1, 2)
    assert [c[0] for c in calls] == ["init_process_group"]
    assert calls[0][1] == "gloo" and calls[0][2] is None


def test_an_explicit_nccl_setting_is_kept(monkeypatch):
    calls = []
    _fake_cuda(monkeypatch, calls)
    monkeypatch.setenv("NCCL_COMM_SPLIT_SHARE_RESOURCES", "0")
    parallel_launch._init_group("nccl", object(), 0, 2)
    assert calls[-1][3] == "0"


def test_core_nccl_defaults_load_without_importing_unsloth():
    sys.modules.pop("_studio_unsloth_nccl_env", None)
    before = "unsloth" in sys.modules
    core = parallel_launch._core_nccl_env()
    assert core is not None and callable(core.init_default_process_group)
    assert ("unsloth" in sys.modules) == before
