# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Vulkan on an AMD APU with fixed graphics memory under Windows maps weights that are larger than
the free RAM: Qwen4-35B-A3B (36 GB) took 266 to 304 s to start unmapped on Strix Halo with 32 GB of
RAM, 46 to 52 s mapped. A 17 GB model starts faster unmapped and keeps its mode."""

from __future__ import annotations

import os
import shutil

import pytest

import core.inference.llama_cpp as llama_cpp_module
from core.inference.llama_cpp import LlamaCppBackend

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
        "UNSLOTH_WINDOWS_APU_MMAP",
        "LLAMA_ARG_LOAD_MODE",
        "LLAMA_ARG_MMAP",
        "LLAMA_ARG_MLOCK",
    ):
        monkeypatch.delenv(name, raising = False)


def _modes(
    tmp_path,
    monkeypatch,
    *,
    weights_gb = 36,
    avail_gb = 24,
    fixed_gb = 96,
    platform = "win32",
    igpu = True,
    name = RADEON,
    vulkan = True,
    **asked,
):
    memory = [(0, 90 * 1024, 0)] if igpu else [(0, 30 * 1024, 32 * 1024)]
    backend, gguf = _backend(tmp_path, vulkan = vulkan, memory = memory)
    backend._get_gguf_size_bytes = lambda _path: weights_gb * GIB
    backend._gguf_read_bytes = lambda _path, **_kw: weights_gb * GIB
    with monkeypatch.context() as mp:
        caps = dict(LlamaCppBackend.probe_server_capabilities.__func__(LlamaCppBackend, None))
        caps.update(supports_load_mode = True, supports_load_mode_auto = True)
        mp.setattr(LlamaCppBackend, "probe_server_capabilities", lambda *a, **k: caps)
        mp.setattr(
            LlamaCppBackend, "_available_system_memory_mib", staticmethod(lambda: avail_gb * 1024)
        )
        mp.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
        mp.setattr(
            LlamaCppBackend,
            "_igpu_dedicated_memory_bytes",
            staticmethod(lambda *a, **k: fixed_gb * GIB if fixed_gb else None),
        )
        mp.setattr(
            LlamaCppBackend,
            "_run_vulkan_probe",
            staticmethod(
                lambda *a, **k: [{"index": 0, "name": name, "is_igpu": igpu, "type_known": True}]
            ),
        )
        mp.setattr(
            LlamaCppBackend,
            "_windows_apu_carve_out_free_mib",
            staticmethod(lambda: fixed_gb * 1024 - 2048 if fixed_gb else None),
        )
        mp.setattr(llama_cpp_module.sys, "platform", platform)
        # shutil.which needs the real winapi module under a faked win32.
        mp.setattr(shutil, "which", lambda *_a, **_kw: None)
        mp.setattr(llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 64 * 1024)
        mp.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: None)
        cmd = _launch(backend, gguf, **asked)["cmd"]
    return [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "--load-mode"], cmd


def test_weights_larger_than_the_free_ram_are_mapped(tmp_path, monkeypatch):
    modes, cmd = _modes(tmp_path, monkeypatch)
    assert modes == ["mmap"] and "--lazy-mode" not in cmd, cmd


@pytest.mark.parametrize("weights_gb, avail_gb", [(17, 24), (36, 60)])
def test_weights_that_fit_the_free_ram_keep_their_mode(tmp_path, monkeypatch, weights_gb, avail_gb):
    modes, cmd = _modes(tmp_path, monkeypatch, weights_gb = weights_gb, avail_gb = avail_gb)
    assert "mmap" not in modes, cmd


@pytest.mark.parametrize(
    "change",
    [
        {"fixed_gb": 0},
        {"fixed_gb": 8},
        {"weights_gb": 40, "fixed_gb": 32},
        {"igpu": False},
        {"name": "Intel(R) Arc(TM) 140V GPU"},
        {"vulkan": False},
        pytest.param(
            {"platform": "linux"},
            marks = pytest.mark.skipif(not hasattr(os, "uname"), reason = "needs os.uname"),
        ),
    ],
    ids = [
        "size-unread",
        "small-default-block",
        "part-stays-on-the-cpu",
        "card",
        "intel",
        "not-vulkan",
        "linux",
    ],
)
def test_other_loads_keep_their_mode(tmp_path, monkeypatch, change):
    modes, cmd = _modes(tmp_path, monkeypatch, **change)
    monkeypatch.setenv("UNSLOTH_WINDOWS_APU_MMAP", "0")
    again = tmp_path / "off"
    again.mkdir()
    off, _cmd = _modes(again, monkeypatch, **change)
    assert modes == off, cmd


def test_the_switch_turns_it_off(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_WINDOWS_APU_MMAP", "0")
    assert "mmap" not in _modes(tmp_path, monkeypatch)[0]


@pytest.mark.parametrize("mode", ["none", "dio", "mlock"])
def test_a_mode_the_user_chose_stays(tmp_path, monkeypatch, mode):
    assert _modes(tmp_path, monkeypatch, load_mode = mode)[0] == [mode]


def test_a_typed_flag_and_the_environment_stay(tmp_path, monkeypatch):
    first = tmp_path / "flag"
    first.mkdir()
    modes, cmd = _modes(first, monkeypatch, extra_args = ["--no-mmap"])
    assert "mmap" not in modes and "--no-mmap" in cmd
    monkeypatch.setenv("LLAMA_ARG_LOAD_MODE", "none")
    assert "mmap" not in _modes(tmp_path, monkeypatch)[0]
