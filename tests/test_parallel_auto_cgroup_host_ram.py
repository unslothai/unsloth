# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Host RAM reads in the auto planner and the CPU optimizer step respect an enforcing cgroup limit: a fixture
cgroup tree (8 GiB limit, 2 GiB used) under a psutil that reports the whole 64 GiB machine."""

import importlib
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GiB = 1 << 30


def _modules():
    for name, path in (
        ("unsloth", ("unsloth",)),
        ("unsloth.models", ("unsloth", "models")),
        ("unsloth.optimizers", ("unsloth", "optimizers")),
    ):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = [os.path.join(REPO, *path)]
            sys.modules[name] = pkg
    auto = importlib.import_module("unsloth.parallel_auto")
    step = importlib.import_module("unsloth.optimizers.cpu_offload_step")
    for module in (auto, step):
        assert module.__file__.startswith(os.path.join(REPO, "unsloth")), module.__file__
    return auto, step


def _write(directory: Path, **files):
    directory.mkdir(parents = True, exist_ok = True)
    for name, value in files.items():
        (directory / name.replace("__", ".")).write_text(f"{value}\n")


@pytest.fixture
def host(monkeypatch, tmp_path):
    memory_budget = pytest.importorskip("unsloth_zoo.memory_budget")
    if not hasattr(memory_budget, "host_memory_bytes"):
        pytest.skip("unsloth_zoo without memory_budget.host_memory_bytes")
    import psutil
    from unsloth_zoo import hf_xet_tuning

    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: SimpleNamespace(total = 64 * GiB, available = 48 * GiB)
    )
    monkeypatch.setattr(hf_xet_tuning, "CGROUP_ROOT", tmp_path)
    monkeypatch.setattr(hf_xet_tuning, "_proc_self_cgroup", lambda: ["0::/pod"])
    monkeypatch.delenv("UNSLOTH_HOST_BUDGET_CGROUP", raising = False)
    _write(tmp_path / "pod", memory__max = 8 * GiB, memory__high = "max", memory__current = 2 * GiB)
    (tmp_path / "pod" / "memory.stat").write_text("active_file 0\ninactive_file 0\n")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("LOCAL_WORLD_SIZE", "UNSLOTH_PARALLEL_BUDGET_GB"):
        monkeypatch.delenv(name, raising = False)
    return _modules()


def test_planner_reads_the_cgroup_headroom(host, monkeypatch):
    auto, _ = host
    monkeypatch.delenv(auto.BUDGET, raising = False)
    assert auto._host_share() == 6 * GiB
    assert auto._budget() == (6 * GiB, 8 * GiB)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert auto._host_share() == 3 * GiB


def test_cpu_step_fp32_accumulator_respects_the_cgroup(host, monkeypatch):
    _, step = host
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_DTYPE", "float32")
    # 4 GiB of float32 accumulators + the 4 GiB reserve: fits the 48 GiB psutil reports, not the 6 GiB cgroup.
    assert step.ga_accumulator_dtype(GiB) == torch.bfloat16
    assert step.ga_accumulator_dtype(GiB // 4) == torch.float32


def test_cgroup_cap_off_reads_psutil(host, monkeypatch):
    auto, step = host
    monkeypatch.delenv(auto.BUDGET, raising = False)
    monkeypatch.setenv("UNSLOTH_HOST_BUDGET_CGROUP", "0")
    assert auto._host_share() == 48 * GiB
    monkeypatch.setenv("UNSLOTH_CPU_OPTIMIZER_STEP_GA_DTYPE", "float32")
    assert step.ga_accumulator_dtype(GiB) == torch.float32
