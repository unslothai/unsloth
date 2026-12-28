# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""While the screen is off, Windows moves an idle Vulkan model out of the graphics memory of an AMD
integrated GPU. Studio turns on llama.cpp's switch against it, on a build that has the switch."""

from __future__ import annotations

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
ENV = "GGML_VK_UMA_DEVICE_LOCAL"
SWITCH = "UNSLOTH_VULKAN_APU_GPU_MEMORY"
APU, RADEON = "AMD Radeon(TM) 8060S Graphics", "AMD Radeon RX 9070 XT"


@pytest.fixture(autouse = True)
def _clean_env(monkeypatch):
    for name in (ENV, SWITCH):
        monkeypatch.delenv(name, raising = False)


def _build(tmp_path, marker = True):
    lib_dir = tmp_path / "bin"
    lib_dir.mkdir()
    text = b"GGML_VK_VISIBLE_DEVICES\0" + (ENV.encode() + b"\0" if marker else b"")
    (lib_dir / "ggml-vulkan.dll").write_bytes(b"MZ" + text)
    return lib_dir


def _child_env(
    tmp_path,
    monkeypatch,
    *,
    marker = True,
    devices = ((APU, True),),
    known = True,
    fixed_gb = 96,
    weights_gb = 30,
    vulkan = True,
):
    lib_dir = _build(tmp_path, marker)
    backend, gguf = _backend(tmp_path, vulkan = vulkan, memory = [(0, 100 * 1024, 0)])
    backend._get_gguf_size_bytes = lambda _path: weights_gb * GIB
    rows = [
        dict(index = i, name = name, is_igpu = igpu, type_known = known)
        for i, (name, igpu) in enumerate(devices)
    ]
    fakes = {
        "_run_vulkan_probe": lambda *_a, **_kw: [dict(r) for r in rows],
        "_igpu_dedicated_memory_bytes": lambda *_a, **_kw: fixed_gb and fixed_gb * GIB,
        "_gguf_read_bytes": lambda *_a, **_kw: weights_gb * GIB,
        "_available_system_memory_mib": lambda: 64 * 1024,
        "_cgroup_available_memory_mib": lambda: None,
    }
    with monkeypatch.context() as mp:
        for attr, fake in fakes.items():
            mp.setattr(LlamaCppBackend, attr, staticmethod(fake))
        mp.setattr(llama_cpp_module, "_llama_lib_dir", lambda *_a, **_kw: lib_dir)
        mp.setattr(llama_cpp_module.sys, "platform", "win32")
        # shutil.which needs the real winapi module under a faked win32.
        mp.setattr(shutil, "which", lambda *_a, **_kw: None)
        mp.setattr(llama_cpp_module, "_windows_host_commit_headroom_mib", lambda: 64 * 1024)
        mp.setattr(llama_cpp_module, "_windows_pagefile_state", lambda: None)
        return _launch(backend, gguf)["env"]


def test_an_amd_apu_under_windows_gets_the_switch(tmp_path, monkeypatch):
    assert _child_env(tmp_path, monkeypatch).get(ENV) == "2"


@pytest.mark.parametrize(
    "case",
    [
        {"marker": False},
        {"devices": ((RADEON, False),)},
        {"devices": ((APU, True), (RADEON, False))},
        {"devices": (("Intel(R) Arc(TM) Graphics", True),)},
        {"known": False},
        {"fixed_gb": 8, "weights_gb": 4},
        {"fixed_gb": None},
        {"weights_gb": 97},
        {"vulkan": False},
    ],
    ids = str,
)
def test_every_other_launch_stays_as_it_is(tmp_path, monkeypatch, case):
    assert ENV not in _child_env(tmp_path, monkeypatch, **case)


@pytest.mark.parametrize("value", ["off", "0"])
def test_the_switch_turns_it_off(tmp_path, monkeypatch, value):
    monkeypatch.setenv(SWITCH, value)
    assert ENV not in _child_env(tmp_path, monkeypatch)


@pytest.mark.parametrize("value", ["0", "1"])
def test_a_value_set_by_the_user_stays(tmp_path, monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    assert _child_env(tmp_path, monkeypatch).get(ENV) == value


def _asked(
    tmp_path,
    monkeypatch,
    platform = "win32",
    amd_apu = lambda *_a, **_kw: True,
):
    """The rule alone, so a Windows runner can fake Linux too."""
    lib_dir = _build(tmp_path)
    fakes = {
        "_vulkan_targets_are_amd_igpus": amd_apu,
        "_igpu_dedicated_memory_bytes": lambda *_a, **_kw: 96 * GIB,
        "_gguf_read_bytes": lambda *_a, **_kw: 30 * GIB,
    }
    with monkeypatch.context() as mp:
        for attr, fake in fakes.items():
            mp.setattr(LlamaCppBackend, attr, staticmethod(fake))
        mp.setattr(llama_cpp_module, "_llama_lib_dir", lambda *_a, **_kw: lib_dir)
        mp.setattr(llama_cpp_module.sys, "platform", platform)
        return LlamaCppBackend()._windows_apu_gpu_memory({}, "llama-server.exe", "m.gguf")


@pytest.mark.parametrize("platform, wanted", [("win32", True), ("linux", False)])
def test_only_windows_has_the_fault(tmp_path, monkeypatch, platform, wanted):
    assert _asked(tmp_path, monkeypatch, platform) is wanted


def test_unread_hardware_keeps_the_launch(tmp_path, monkeypatch):
    def unread(*_a, **_kw):
        raise OSError("no answer")

    assert _asked(tmp_path, monkeypatch, amd_apu = unread) is False
