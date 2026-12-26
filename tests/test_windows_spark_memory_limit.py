# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""RTX Spark on Windows: memory taken only for speed stays below what Windows still lets programs allocate."""

import os
import sys
import types

import pytest
import torch

GB = 1 << 30
SOURCE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "_windows_commit.py"
)


@pytest.fixture
def pc(monkeypatch):
    """A PC with 112 GB of free GPU memory as CUDA reports it, of which Windows still allows 59."""

    def build(
        platform = "win32",
        integrated = 1,
        hip = None,
    ):
        ns = {"__name__": "windows_commit"}
        with open(SOURCE, encoding = "utf-8") as file:
            exec(compile(file.read(), SOURCE, "exec"), ns)
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(torch.version, "hip", hip, raising = False)
        props = types.SimpleNamespace(is_integrated = integrated)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device = None: props)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: 30 * GB)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: 24 * GB)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        ns["_windows_can_allocate"] = lambda: 59 * GB
        return ns["spare_gpu_bytes"]

    return build


@pytest.mark.parametrize(
    "device", [0, None, "cuda:0", torch.device("cuda", 0), torch.device("cuda")]
)
def test_the_smaller_of_both_counts(pc, device):
    spare = pc()
    assert spare(112 * GB, device) == 55 * GB  # 4 GB stay free for Windows
    assert spare(10 * GB, device) == 10 * GB
    # Blocks that torch holds already are granted: 6 GB of them are unused here.
    assert spare(118 * GB, device, cached = True) == 61 * GB


@pytest.mark.parametrize(
    "where", [dict(platform = "linux"), dict(integrated = 0), dict(hip = "7.2")], ids = str
)
def test_other_cards_and_systems_are_as_before(pc, where):
    assert pc(**where)(112 * GB, 0) == 112 * GB


def test_the_switch(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_COMMIT_LIMIT", "0")
    assert pc()(112 * GB, 0) == 112 * GB


def test_an_error_keeps_the_count_of_cuda(pc):
    spare = pc()

    def fail():
        raise OSError("GlobalMemoryStatusEx failed")

    spare.__globals__["_windows_can_allocate"] = fail
    assert spare(112 * GB, 0) == 112 * GB


@pytest.mark.parametrize(
    "left, allocated, where, returned",
    [
        (15 * GB, 24 * GB, {}, True),
        (17 * GB, 24 * GB, {}, False),  # Windows has enough left
        (15 * GB, 30 * GB, {}, False),  # nothing unused to give back
        (15 * GB, 24 * GB, dict(platform = "linux"), False),
        (15 * GB, 24 * GB, dict(integrated = 0), False),
        (15 * GB, 24 * GB, dict(hip = "7.2"), False),
    ],
    ids = str,
)
def test_unused_blocks_go_back_when_windows_runs_short(
    pc, monkeypatch, left, allocated, where, returned
):
    calls = []
    ns = pc(**where).__globals__
    ns["_windows_can_allocate"] = lambda: left
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: allocated)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    assert ns["return_cached_memory"]() is returned
    assert len(calls) == returned


def test_the_switch_also_stops_giving_blocks_back(pc, monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_COMMIT_LIMIT", "0")
    ns = pc().__globals__
    ns["_windows_can_allocate"] = lambda: GB
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("switched off"))
    assert ns["return_cached_memory"]() is False


def test_every_training_batch_asks_on_windows_only(monkeypatch):
    pytest.importorskip("transformers")
    from transformers import Trainer
    from unsloth.models import _utils

    _utils.patch_gradient_accumulation_fix(Trainer)
    windows = sys.platform == "win32"
    assert Trainer.__dict__.get("_unsloth_returns_cached_memory", False) is windows
    if windows:
        calls = []
        monkeypatch.setattr(_utils, "return_cached_memory", lambda: calls.append(1))
        with pytest.raises(Exception):
            Trainer.training_step(
                types.SimpleNamespace(model = None), None, {}
            )  # stops after the question
        assert calls == [1]


@pytest.mark.skipif(sys.platform != "win32", reason = "asks Windows")
def test_windows_answers():
    ns = {"__name__": "windows_commit"}
    with open(SOURCE, encoding = "utf-8") as file:
        exec(compile(file.read(), SOURCE, "exec"), ns)
    assert ns["_windows_can_allocate"]() > 1 << 20
