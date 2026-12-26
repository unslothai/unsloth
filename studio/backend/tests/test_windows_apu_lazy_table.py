# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vulkan on an AMD APU under Windows leaves the lookup table of a model larger than the free RAM on
the disk."""

from __future__ import annotations

import os
import shutil
import subprocess
from unittest.mock import patch

import pytest

import core.inference.llama_cpp as llama_cpp_module
from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

from .test_llama_cpp_placement import (  # noqa: F401 -- fixtures by name
    _REAL_POPEN,
    _backend,
    _launch,
    _pinned_host_available_ram,
    _pinned_host_ram,
)

GIB = 1024**3
RADEON = "AMD Radeon(TM) 8060S Graphics"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (
        "UNSLOTH_ALLOW_HOST_OFFLOAD",
        "LLAMA_ARG_LAZY_MODE",
        "LLAMA_ARG_LOAD_MODE",
        "LLAMA_ARG_MMAP",
        "LLAMA_ARG_MLOCK",
    ):
        monkeypatch.delenv(name, raising = False)


def _launch_refusing_to_map(backend, gguf, **asked):
    """Every start with ``--lazy-mode on`` ends like llama-server on a folder that refuses mapping."""
    line = "llama_model_load: error loading model: MapViewOfFile failed: Access is denied."
    cmds = []

    class Process:
        pid = 2**31 - 1

        def __init__(self, refused):
            self.stdout = iter([line + "\n"] if refused else [])
            self.returncode = 1 if refused else None

        def poll(self):
            return self.returncode

        def wait(self, timeout = None):
            return self.returncode or 0

        def terminate(self):
            pass

        kill = terminate

    def fake_popen(cmd, **kwargs):
        if not cmd or str(cmd[0]) != "/fake/llama-server":
            return _REAL_POPEN(cmd, **kwargs)
        cmds.append(list(cmd))
        return Process(_values(cmd, "--lazy-mode") == ["on"])

    def health(timeout, **_kw):
        refused = backend._process.returncode is not None
        if refused:
            backend._stdout_lines = [line]
        return not refused

    backend._wait_for_health = health
    with patch.object(subprocess, "Popen", side_effect = fake_popen):
        assert backend.load_model(
            GgufLoadIntent(gguf_path = str(gguf), model_identifier = "test", **asked)
        )
    return {"cmd": cmds}


def _values(cmd, flag):
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == flag]


def _start(
    tmp_path,
    monkeypatch,
    *,
    weights_gb = 36,
    avail_gb = 24,
    fixed_gb = 96,
    held_gb = 2,
    platform = "win32",
    igpu = True,
    name = RADEON,
    vulkan = True,
    table_gb = 11,
    rule = True,
    launch = _launch,
    **asked,
):
    """The llama-server command. ``held_gb``: what other programs keep in the fixed memory, idle, so
    only "Total Committed" counts it. Vulkan reads the free part plus 8 GB shared with the RAM."""
    free_gb = fixed_gb - 2 if fixed_gb else None
    row = (0, ((free_gb or 0) + 7) * 1024, 0) if igpu else (0, 30 * 1024, 32 * 1024)
    backend, gguf = _backend(tmp_path, vulkan = vulkan, memory = [row])
    backend._get_gguf_size_bytes = lambda _path: weights_gb * GIB
    fakes = {
        "_available_system_memory_mib": lambda: avail_gb * 1024,
        "_cgroup_available_memory_mib": lambda: None,
        "_igpu_dedicated_memory_bytes": lambda *a, **k: fixed_gb * GIB or None,
        "_igpu_dedicated_used_bytes": lambda counter = "Dedicated Usage": (
            2 * GIB if counter != "Total Committed" else held_gb and held_gb * GIB
        ),
        "_lazy_read_host_bytes": lambda *a, **k: table_gb * GIB,
        "_windows_apu_carve_out_free_mib": lambda: free_gb and free_gb * 1024,
        "_run_vulkan_probe": lambda *a, **k: [
            {"index": 0, "name": name, "is_igpu": igpu, "type_known": True}
        ],
    }
    with monkeypatch.context() as mp:
        caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
        caps.update(
            supports_load_mode = True,
            supports_load_mode_auto = True,
            supports_lazy_mode = True,
            lazy_mode_flag = "--lazy-mode",
        )
        mp.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
        for attr, fake in fakes.items():
            mp.setattr(LlamaCppBackend, attr, staticmethod(fake))
        if not rule:
            mp.setattr(LlamaCppBackend, "_windows_apu_lazy_table_flags", lambda *a, **k: [])
        mp.setattr(llama_cpp_module.sys, "platform", platform)
        # shutil.which needs the real winapi module under a faked win32.
        mp.setattr(shutil, "which", lambda *_a, **_kw: None)
        mp.setattr(llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 64 * 1024)
        mp.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: None)
        return launch(backend, gguf, **asked)["cmd"]


def _same_as_without_the_rule(tmp_path, monkeypatch, **case):
    seen = []
    for rule in (True, False):
        home = tmp_path / str(rule)
        home.mkdir()
        cmd = _start(home, monkeypatch, rule = rule, **case)
        skip = {i + 1 for i, tok in enumerate(cmd) if tok in ("-m", "--port", "--api-key-file")}
        seen.append([tok for i, tok in enumerate(cmd) if i and i not in skip])
    assert seen[0] == seen[1]


def test_the_table_of_a_model_larger_than_the_free_ram_stays_on_the_disk(tmp_path, monkeypatch):
    cmd = _start(tmp_path, monkeypatch)
    assert _values(cmd, "--lazy-mode") == ["on"] and "--load-mode" not in cmd, cmd
    assert _values(cmd, "--fit") == ["off"], cmd


def test_a_folder_that_refuses_mapping_starts_without_the_rule(tmp_path, monkeypatch):
    first, second = _start(tmp_path, monkeypatch, launch = _launch_refusing_to_map)
    assert _values(first, "--lazy-mode") == ["on"], first
    assert "--lazy-mode" not in second and _values(second, "--device") == ["Vulkan0"], second


@pytest.mark.parametrize(
    "change",
    [
        {"table_gb": 0},
        {"weights_gb": 17},
        {"weights_gb": 90, "gpu_memory_mode": "manual"},
        {"avail_gb": 60},
        {"fixed_gb": 0},
        {"weights_gb": 7, "avail_gb": 5, "fixed_gb": 12},
        {"weights_gb": 40, "fixed_gb": 32},
        {"held_gb": 25},
        {"weights_gb": 60, "fixed_gb": 63, "held_gb": 4},
        {"held_gb": None},
        {"igpu": False},
        {"name": "Intel(R) Arc(TM) 140V GPU"},
        {"vulkan": False},
        {"load_mode": "none"},
        {"load_mode": "dio"},
        {"extra_args": ["--no-mmap"]},
        {"extra_args": ["--lazy-mode", "off"]},
        pytest.param(
            {"platform": "linux"},
            marks = pytest.mark.skipif(not hasattr(os, "uname"), reason = "needs os.uname"),
        ),
    ],
    ids = [
        "no-lookup-table",
        "fits-the-free-ram",
        "llama-cpp-may-leave-layers-on-the-cpu",
        "more-free-ram",
        "size-unread",
        "small-fixed-memory",
        "part-stays-on-the-cpu",
        "an-idle-model-holds-the-memory",
        "others-leave-too-little",
        "usage-unread",
        "card",
        "intel",
        "not-vulkan",
        "none-chosen",
        "dio-chosen",
        "no-mmap-typed",
        "lazy-mode-off-typed",
        "linux",
    ],
)
def test_other_loads_stay_as_they_are(tmp_path, monkeypatch, change):
    _same_as_without_the_rule(tmp_path, monkeypatch, **change)


@pytest.mark.parametrize(
    "name, value", [("LLAMA_ARG_LAZY_MODE", "off"), ("LLAMA_ARG_LOAD_MODE", "none")]
)
def test_a_choice_in_the_environment_stays(tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    _same_as_without_the_rule(tmp_path, monkeypatch)
