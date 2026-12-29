# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import sys
import threading
from types import SimpleNamespace

import pytest

from utils.hardware import hardware, nvidia, torch_facts

CARD = ("0000:01:00.0", False, 24 << 30, "NVIDIA GeForce RTX 4090")
NONE = {"cuda": None, "hip": None, "xpu": None}
CUDA = {**NONE, "cuda": "13.0"}


@pytest.fixture
def installed(monkeypatch):
    def _install(
        label,
        build,
        cards = (),
        driver = 13,
    ):
        monkeypatch.setattr(hardware, "_installed_torch_label_on_disk", lambda: label)
        monkeypatch.setattr(hardware, "_installed_torch_markers_on_disk", lambda: build)
        monkeypatch.setattr(nvidia, "get_cuda_device_info", lambda: cards)
        monkeypatch.setattr(nvidia, "cuda_driver_major", lambda: driver)

    for name in [n for n in sys.modules if n.partition(".")[0] == "torch"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(hardware, "is_apple_silicon", lambda: False)
    monkeypatch.delenv("UNSLOTH_STUDIO_TORCH_FACTS", raising = False)
    monkeypatch.setattr(hardware, "TORCH_IMPORT_ERROR", None)
    for name in ("CHAT_ONLY", "CHAT_ONLY_REASON", "IS_ROCM", "_VERDICT_FROM_TORCH_FILES"):
        monkeypatch.setattr(hardware, name, getattr(hardware, name))
    monkeypatch.setattr(hardware, "_CPU_TRAINING_REASON", None)
    monkeypatch.setattr(hardware, "DETECTION_COMPLETE", threading.Event())
    monkeypatch.setattr(hardware, "DEVICE", None)
    monkeypatch.setattr(hardware, "_cuda_device_names", lambda: [CARD[3], CARD[3]])
    monkeypatch.setattr(hardware, "get_physical_gpu_inventory", lambda **_: {"devices": []})
    return _install


@pytest.mark.parametrize(
    "label, build, cards, count, device",
    [
        ("2.14.0+cu130", CUDA, [CARD, CARD], 2, hardware.DeviceType.CUDA),
        ("2.14.0", CUDA, [CARD], 1, hardware.DeviceType.CUDA),
        ("2.14.0+cu130", CUDA, [], 0, hardware.DeviceType.CPU),
        ("2.14.0+cpu", NONE, [CARD], 0, hardware.DeviceType.CPU),
    ],
)
def test_a_cuda_or_cpu_build_is_answered_without_torch(
    installed, label, build, cards, count, device
):
    installed(label, build, cards)
    torch = torch_facts.torch_facts()
    assert (torch.cuda.device_count(), torch.cuda.is_available()) == (count, count > 0)
    assert torch.version.cuda == build["cuda"] and not torch.xpu.is_available()
    assert hardware.ensure_hardware_detected() == device
    assert hardware.CHAT_ONLY is (device == hardware.DeviceType.CPU)
    assert "torch" not in sys.modules


@pytest.mark.parametrize(
    "label, build, cards, driver",
    [
        ("2.14.0+cu130", CUDA, [CARD], 12),
        ("2.14.0+cu130", CUDA, [CARD], None),
        ("2.14.0+cu130", CUDA, None, 13),
        ("2.14.0+rocm7.1", {**NONE, "hip": "7.1"}, [], 13),
        ("2.14.0+rocmsdk20261116", NONE, [], 13),
        ("2.14.0+xpu", {**NONE, "xpu": "20260200"}, [], 13),
        ("", NONE, [], 13),
    ],
)
def test_torch_answers_what_the_files_and_the_driver_cannot(installed, label, build, cards, driver):
    installed(label, build, cards, driver)
    assert torch_facts.unloaded_torch() is None


def test_a_loaded_a_broken_and_a_switched_off_torch_answer_themselves(installed, monkeypatch):
    installed("2.14.0+cu130", CUDA, [CARD])
    assert torch_facts.unloaded_torch() is not None
    with monkeypatch.context() as patch:
        patch.setenv("UNSLOTH_STUDIO_TORCH_FACTS", "0")
        assert torch_facts.unloaded_torch() is None
    with monkeypatch.context() as patch:
        patch.setattr(hardware, "TORCH_IMPORT_ERROR", "OSError(4551)")
        assert torch_facts.unloaded_torch() is None
    loaded = object()
    monkeypatch.setitem(sys.modules, "torch", loaded)
    assert torch_facts.torch_facts() is loaded


def test_training_asks_torch_itself_and_its_answer_wins(installed, monkeypatch):
    installed("2.14.0+cu130", CUDA, [CARD])
    assert hardware.get_device() == hardware.DeviceType.CUDA

    def refused():
        hardware.TORCH_IMPORT_ERROR = "OSError(4551)"
        return False

    monkeypatch.setattr(hardware, "_has_torch", refused)
    hardware.confirm_torch_in_background()
    hardware._confirm_thread.join(30)
    assert not hardware.confirming_torch()
    assert hardware.get_device() == hardware.DeviceType.CPU
    assert (hardware.CHAT_ONLY, hardware.CHAT_ONLY_REASON) == (True, "detection_failed")


def test_the_verdict_is_read_again_once_torch_is_loaded(installed, monkeypatch):
    installed("2.14.0+cu130", CUDA, [CARD])
    assert hardware.get_device() == hardware.DeviceType.CUDA
    cuda = SimpleNamespace(is_available = lambda: False, device_count = lambda: 0)
    torch = SimpleNamespace(cuda = cuda, __version__ = "2.14.0+cu130", version = SimpleNamespace())
    torch.__spec__ = SimpleNamespace(_initializing = True)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert hardware.get_device() == hardware.DeviceType.CUDA
    torch.__spec__ = None
    assert hardware.get_device() == hardware.DeviceType.CPU
