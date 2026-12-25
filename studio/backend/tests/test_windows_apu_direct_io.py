# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vulkan on an AMD APU under Windows reads weights that fit its fixed memory but not the free RAM
past the file cache."""

from __future__ import annotations

import os
import shutil

import pytest

import core.inference.llama_cpp as llama_cpp_module
from core.inference.llama_cpp import LlamaCppBackend

from .test_host_oversized_drops_mlock import _vulkan_install
from .test_llama_cpp_placement import (  # noqa: F401 -- fixtures by name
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
        "UNSLOTH_WINDOWS_APU_DIRECT_IO",
        "LLAMA_ARG_LOAD_MODE",
        "LLAMA_ARG_MMAP",
        "LLAMA_ARG_MLOCK",
    ):
        monkeypatch.delenv(name, raising = False)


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
    table_gb = 0,
    launched = None,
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
        mp.setattr(llama_cpp_module.sys, "platform", platform)
        # shutil.which needs the real winapi module under a faked win32.
        mp.setattr(shutil, "which", lambda *_a, **_kw: None)
        mp.setattr(llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 64 * 1024)
        mp.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: None)
        cmd = _launch(backend, gguf, **asked)["cmd"]
    if launched is not None:
        launched.append(backend)
    return cmd


def test_weights_larger_than_the_free_ram_skip_the_file_cache(tmp_path, monkeypatch):
    cmd = _start(tmp_path, monkeypatch)
    assert _values(cmd, "--load-mode") == ["dio"], cmd
    assert _values(cmd, "--fit") == ["off"] and "--lazy-mode" not in cmd, cmd


def test_a_large_lookup_table_stays_on_the_disk(tmp_path, monkeypatch):
    cmd = _start(tmp_path, monkeypatch, table_gb = 11)
    assert _values(cmd, "--load-mode") == ["dio"] and _values(cmd, "--lazy-mode") == ["on"], cmd


def test_a_start_without_the_gpu_gives_it_up(tmp_path, monkeypatch):
    launched = []
    cmd = _start(tmp_path, monkeypatch, launched = launched)
    (backend,) = launched
    # The next message must not reload the model for it.
    assert backend._memory_direct_io is True and backend._memory_policy_active is False
    binary = _vulkan_install(tmp_path, monkeypatch)
    backend._llama_server_env_for_binary = lambda _binary: {"PATH": "/p", "LD_LIBRARY_PATH": "/p"}
    replay = backend._prepare_cpu_fallback_launch(
        binary, [binary, *cmd[1:]], {}, {"supports_load_mode": True}, avail_mib = 24 * 1024
    )
    try:
        assert replay is not None and "dio" not in replay[0], replay
    finally:
        backend._cleanup_cpu_fallback_runtime()


@pytest.mark.parametrize(
    "change",
    [
        {"weights_gb": 17},
        {"weights_gb": 90, "gpu_memory_mode": "manual"},
        {"avail_gb": 60},
        {"fixed_gb": 0},
        {"weights_gb": 7, "avail_gb": 5, "fixed_gb": 12},
        {"weights_gb": 40, "fixed_gb": 32},
        {"held_gb": 70},
        {"held_gb": None},
        {"igpu": False},
        {"name": "Intel(R) Arc(TM) 140V GPU"},
        {"vulkan": False},
        pytest.param(
            {"platform": "linux"},
            marks = pytest.mark.skipif(not hasattr(os, "uname"), reason = "needs os.uname"),
        ),
    ],
    ids = [
        "fits-the-free-ram",
        "llama-cpp-may-leave-layers-on-the-cpu",
        "more-free-ram",
        "size-unread",
        "small-fixed-memory",
        "part-stays-on-the-cpu",
        "an-idle-model-holds-the-memory",
        "usage-unread",
        "card",
        "intel",
        "not-vulkan",
        "linux",
    ],
)
def test_other_loads_keep_their_mode(tmp_path, monkeypatch, change):
    cmd = _start(tmp_path, monkeypatch, **change)
    assert not {"dio", "mmap"} & set(_values(cmd, "--load-mode")), cmd


def test_the_switch_turns_it_off(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_APU_DIRECT_IO", "0")
    assert "--load-mode" not in _start(tmp_path, monkeypatch)


@pytest.mark.parametrize("mode", ["none", "dio", "mlock"])
def test_a_mode_the_user_chose_stays(tmp_path, monkeypatch, mode):
    assert _values(_start(tmp_path, monkeypatch, load_mode = mode), "--load-mode") == [mode]


def test_a_typed_flag_stays(tmp_path, monkeypatch):
    cmd = _start(tmp_path, monkeypatch, extra_args = ["--no-mmap"])
    assert "--load-mode" not in cmd and "--no-mmap" in cmd


def test_a_mode_from_the_environment_stays(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_ARG_LOAD_MODE", "none")
    assert "--load-mode" not in _start(tmp_path, monkeypatch)
