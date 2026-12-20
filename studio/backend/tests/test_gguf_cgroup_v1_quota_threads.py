# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A cgroup v1 CFS quota caps the --threads Studio passes on Linux, with or without a narrower cpuset."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

import core.inference.cpu_quota as cpu_quota
import core.inference.llama_cpp as llama_cpp
import utils.cpu_threads as cpu_threads

_TESTS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_cpu_auto_ctx_for_v1_quota", _TESTS_DIR / "test_cpu_auto_context_fits_host_ram.py"
)
_ctx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ctx)

PERIOD = 100_000


def _v1_hierarchy(
    tmp_path,
    quotas,
    proc_path = "/kubepods/pod1/ctr",
):
    """A fake cgroup v1 cpu mount: ``quotas`` maps a path under the mount to its cpu.cfs_quota_us."""
    root = tmp_path / "cpu,cpuacct"
    root.mkdir()
    for rel, quota in quotas.items():
        d = root / rel.strip("/") if rel.strip("/") else root
        d.mkdir(parents = True, exist_ok = True)
        (d / "cpu.cfs_quota_us").write_text(f"{quota}\n", encoding = "utf-8")
        (d / "cpu.cfs_period_us").write_text(f"{PERIOD}\n", encoding = "utf-8")
    proc = tmp_path / "proc_self_cgroup"
    proc.write_text(
        f"12:memory:{proc_path}\n4:cpu,cpuacct:{proc_path}\n1:name=systemd:{proc_path}\n",
        encoding = "utf-8",
    )
    return root, proc


def _restricted_v1_host(monkeypatch, root, proc):
    """16 logical / 8 physical x86 Linux, a v1 cpuset leaving 8 CPUs, no cgroup v2 cpu.max."""
    fake = types.ModuleType("psutil")
    fake.cpu_count = lambda logical = True: 16 if logical else 8
    monkeypatch.setitem(sys.modules, "psutil", fake)
    monkeypatch.setattr(llama_cpp.sys, "platform", "linux")
    # A complete uname result: torch's first import reads it, and a bare stand-in breaks that import for later tests.
    x86 = os.uname_result(("Linux", "host", "6.8.0", "#1", "x86_64"))
    monkeypatch.setattr(llama_cpp.os, "uname", lambda: x86, raising = False)
    monkeypatch.setattr(
        llama_cpp.os, "sched_getaffinity", lambda _pid: set(range(8)), raising = False
    )
    monkeypatch.setattr(llama_cpp, "_linux_math_core_count", lambda: 8)
    monkeypatch.setattr(cpu_quota, "_cgroup_cpu_limit", lambda *a, **k: None)
    monkeypatch.setattr(cpu_threads, "_CGROUP_V1_CPU_DIRS", (str(root),))
    monkeypatch.setattr(cpu_threads, "_PROC_CGROUP", str(proc))
    monkeypatch.delenv("UNSLOTH_CPU_THREADS", raising = False)
    monkeypatch.delenv("UNSLOTH_GGUF_WHOLE_CPU_QUOTA", raising = False)
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend,
        "_binary_ships_no_gpu_backend",
        staticmethod(lambda *_a, **_kw: True),
    )
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_apple_metal_memory_budget_bytes", staticmethod(lambda: 0)
    )
    monkeypatch.setattr(
        llama_cpp.LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: 16 * 1024)
    )


def _launched_threads(tmp_path, **kwargs):
    backend, gguf = _ctx._placement._backend(tmp_path, vulkan = False, memory = [])
    result = _ctx._placement._launch(backend, gguf, n_ctx = 8192, **kwargs)
    return _ctx._placement._launched(result, "--threads")


@pytest.mark.parametrize(
    "quotas, proc_path, want",
    [
        # Quota on the process's own cgroup: 8 workers on 2 CPUs of budget is the measured slowdown.
        ({"/kubepods/pod1/ctr": 2 * PERIOD}, "/kubepods/pod1/ctr", "2"),
        # Near-integer quotas floor (2.02 -> 2); a real fraction keeps one partly funded worker (2.5 -> 3).
        ({"/kubepods/pod1/ctr": 202_000}, "/kubepods/pod1/ctr", "2"),
        ({"/kubepods/pod1/ctr": 250_000}, "/kubepods/pod1/ctr", "3"),
        ({"/kubepods/pod1/ctr": 50_000}, "/kubepods/pod1/ctr", "1"),
        # Hidden quota: the leaf is unlimited (-1) and the limit sits on a parent cgroup.
        ({"/kubepods/pod1/ctr": -1, "/kubepods/pod1": 2 * PERIOD}, "/kubepods/pod1/ctr", "2"),
        # Hidden quota: a namespaced container mount, where /proc/self/cgroup names a host path absent from it.
        ({"/": 2 * PERIOD}, "/docker/0123abcd", "2"),
        # No v1 quota, or one wider than the cpuset: the cpuset count stands.
        ({"/kubepods/pod1/ctr": -1}, "/kubepods/pod1/ctr", "8"),
        ({"/kubepods/pod1/ctr": 12 * PERIOD}, "/kubepods/pod1/ctr", "8"),
    ],
    ids = [
        "leaf-2",
        "near-int-2.02",
        "frac-2.5",
        "sub-one",
        "parent",
        "namespaced",
        "unlimited",
        "wide",
    ],
)
def test_v1_quota_caps_the_launched_threads(tmp_path, monkeypatch, quotas, proc_path, want):
    root, proc = _v1_hierarchy(tmp_path, quotas, proc_path)
    _restricted_v1_host(monkeypatch, root, proc)
    assert _launched_threads(tmp_path) == want


def test_kill_switch_and_explicit_threads_keep_the_cpuset_count(tmp_path, monkeypatch):
    root, proc = _v1_hierarchy(tmp_path, {"/kubepods/pod1/ctr": 2 * PERIOD})
    _restricted_v1_host(monkeypatch, root, proc)
    assert _launched_threads(tmp_path) == "2"
    # The caller's own count is never second-guessed.
    assert _launched_threads(tmp_path, n_threads = 6) == "6"
    monkeypatch.setenv("UNSLOTH_CPU_THREADS", "5")
    assert _launched_threads(tmp_path) == "5"
    monkeypatch.delenv("UNSLOTH_CPU_THREADS")
    monkeypatch.setenv("UNSLOTH_GGUF_WHOLE_CPU_QUOTA", "0")
    assert _launched_threads(tmp_path) == "8"


def test_an_explicit_cpu_mask_still_gets_no_threads(tmp_path, monkeypatch):
    root, proc = _v1_hierarchy(tmp_path, {"/kubepods/pod1/ctr": 2 * PERIOD})
    _restricted_v1_host(monkeypatch, root, proc)
    assert _launched_threads(tmp_path, extra_args = ["-C", "0x3"]) is None


@pytest.mark.parametrize(
    "quota, want",
    [(2 * PERIOD, "2"), (250_000, "3"), (-1, None), (16 * PERIOD, None)],
    ids = ["quota-2", "frac-2.5", "unlimited", "quota-all"],
)
def test_v1_quota_alone_restricts_an_unmasked_host(tmp_path, monkeypatch, quota, want):
    # docker --cpus on cgroup v1: every CPU visible, only the CFS quota limits.
    root, proc = _v1_hierarchy(tmp_path, {"/kubepods/pod1/ctr": quota})
    _restricted_v1_host(monkeypatch, root, proc)
    monkeypatch.setattr(
        llama_cpp.os, "sched_getaffinity", lambda _pid: set(range(16)), raising = False
    )
    assert _launched_threads(tmp_path) == want
    monkeypatch.setenv("UNSLOTH_GGUF_WHOLE_CPU_QUOTA", "0")
    assert _launched_threads(tmp_path) is None
