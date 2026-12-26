# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The FP8 / FP4 export finds the CPU on a machine without a card, on Windows too."""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch

FILE = Path(__file__).resolve().parents[1] / "unsloth" / "_compressed_quantize.py"
spec = importlib.util.spec_from_file_location("compressed_quantize_child", FILE)
child = importlib.util.module_from_spec(spec)
spec.loader.exec_module(child)


def _windows():
    # Windows has no os.sysconf.
    raise AttributeError("module 'os' has no attribute 'sysconf'")


@pytest.fixture
def dispatch(monkeypatch):
    package = types.ModuleType("compressed_tensors")
    offload = types.ModuleType("compressed_tensors.offload")
    offload.dispatch = types.ModuleType("compressed_tensors.offload.dispatch")
    package.offload = offload
    for module in (package, offload, offload.dispatch):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch, "accelerator"):
        monkeypatch.setattr(torch.accelerator, "is_available", lambda *args, **kwargs: False)
    return offload.dispatch


@pytest.mark.parametrize("original", [_windows, dict])
def test_the_cpu_is_filled_in(dispatch, original):
    dispatch.get_device_memory = original
    assert child._use_the_cpu_without_a_card()
    ((device, memory),) = dispatch.get_device_memory().items()
    assert device == torch.device("cpu") and memory > 1 << 28


def test_what_works_is_kept(dispatch, monkeypatch):
    def works():
        return {torch.device("cpu"): 1}

    dispatch.get_device_memory = works
    assert not child._use_the_cpu_without_a_card()
    assert dispatch.get_device_memory is works
    dispatch.get_device_memory = _windows
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert not child._use_the_cpu_without_a_card()
    assert dispatch.get_device_memory is _windows


def test_older_versions_without_the_function(dispatch):
    assert not child._use_the_cpu_without_a_card()


def test_with_the_installed_version(monkeypatch):
    dispatch = pytest.importorskip("compressed_tensors.offload.dispatch")
    if torch.cuda.is_available() or torch.accelerator.is_available():
        pytest.skip("needs a machine without an accelerator")
    if not hasattr(dispatch, "get_device_memory"):
        pytest.skip("no such function in this version")
    monkeypatch.setattr(dispatch, "get_device_memory", dispatch.get_device_memory)
    monkeypatch.delattr(os, "sysconf", raising = False)
    child._use_the_cpu_without_a_card()
    assert dispatch.get_device_memory()[torch.device("cpu")] > 1 << 28
