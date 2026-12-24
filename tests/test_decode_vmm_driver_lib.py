# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""CPU checks of which CUDA driver library _decode_vmm loads per platform (no GPU, no driver needed)."""

import importlib.util
import os
import sys

import pytest
import torch

_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "unsloth",
    "models",
    "_decode_vmm.py",
)


@pytest.fixture
def V():
    # Loaded from the file so the check needs neither a GPU nor the unsloth package import.
    spec = importlib.util.spec_from_file_location("_decode_vmm_under_test", _PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeDriver:
    """Every cu* symbol, with cuDeviceGet / cuDeviceGetAttribute answering 'VMM supported'."""

    def __init__(self, vmm = 1):
        self.vmm = vmm

    def __getattr__(self, name):
        if not name.startswith("cu"):
            raise AttributeError(name)

        def fn(*args):
            if name == "cuDeviceGetAttribute":
                args[0]._obj.value = self.vmm
            return 0

        self.__dict__[name] = fn
        return fn


def _patch(
    monkeypatch,
    V,
    platform,
    hip = None,
    vmm = 1,
):
    loaded = []

    def CDLL(name, *args, **kwargs):
        loaded.append(name)
        return _FakeDriver(vmm)

    monkeypatch.setattr(V.sys, "platform", platform)
    monkeypatch.setattr(V.ctypes, "CDLL", CDLL)
    monkeypatch.setattr(V.torch.version, "hip", hip)
    monkeypatch.delenv("UNSLOTH_DECODE_GRAPHS_VMM", raising = False)
    return loaded


@pytest.mark.parametrize("platform, expected", [("linux", "libcuda.so.1"), ("win32", "nvcuda.dll")])
def test_driver_library_per_platform(monkeypatch, V, platform, expected):
    loaded = _patch(monkeypatch, V, platform)
    assert V._lib() is not False
    assert loaded == [expected]
    assert V.available(torch.device("cuda", 0)) is True


@pytest.mark.parametrize("platform", ["darwin", "cygwin"])
def test_no_driver_elsewhere(monkeypatch, V, platform):
    loaded = _patch(monkeypatch, V, platform)
    assert V._lib() is False and loaded == []
    assert V.available(torch.device("cuda", 0)) is False


def test_rocm_skips_driver(monkeypatch, V):
    loaded = _patch(monkeypatch, V, "win32", hip = "6.4")
    assert V._lib() is False and loaded == []


def test_windows_keeps_attribute_probe_and_kill_switch(monkeypatch, V):
    _patch(monkeypatch, V, "win32", vmm = 0)
    assert V.available(torch.device("cuda", 0)) is False  # device without VMM support
    V._SUPPORTED.clear()
    V._CUDA = None
    _patch(monkeypatch, V, "win32", vmm = 1)
    monkeypatch.setenv("UNSLOTH_DECODE_GRAPHS_VMM", "0")
    assert V.available(torch.device("cuda", 0)) is False
    monkeypatch.delenv("UNSLOTH_DECODE_GRAPHS_VMM")
    assert V.available(torch.device("cuda", 0)) is True


def test_missing_driver_library(monkeypatch, V):
    def CDLL(name, *args, **kwargs):
        raise OSError(f"could not load {name}")

    monkeypatch.setattr(V.sys, "platform", "win32")
    monkeypatch.setattr(V.ctypes, "CDLL", CDLL)
    monkeypatch.setattr(V.torch.version, "hip", None)
    assert V._lib() is False
    assert V.available(torch.device("cuda", 0)) is False
