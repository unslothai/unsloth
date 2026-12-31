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
    for name in (
        "CHAT_ONLY",
        "CHAT_ONLY_REASON",
        "IS_ROCM",
        "_VERDICT_FROM_TORCH_FILES",
        "_confirm_thread",
    ):
        monkeypatch.setattr(hardware, name, getattr(hardware, name))
    monkeypatch.setattr(hardware, "_CPU_TRAINING_REASON", None)
    monkeypatch.setattr(hardware, "_HELPER_CONFIRMED_GENERATION", None)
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
    _helper_says(monkeypatch, (1, ""))
    hardware.confirm_torch_in_background()
    hardware._confirm_thread.join(30)
    assert not hardware.confirming_torch()
    assert hardware.get_device() == hardware.DeviceType.CPU
    assert (hardware.CHAT_ONLY, hardware.CHAT_ONLY_REASON) == (True, "detection_failed")


def _helper_says(monkeypatch, *answers):
    asked = []

    def run(command, **_):
        asked.append(command)
        code, out = answers[min(len(asked), len(answers)) - 1]
        return SimpleNamespace(returncode = code, stdout = out, stderr = "")

    monkeypatch.setattr(torch_facts.subprocess, "run", run)
    return asked


def test_training_and_export_learn_from_a_helper_what_torch_says(installed, monkeypatch):
    installed("2.14.0+cu130", CUDA, [CARD])
    monkeypatch.setattr(
        hardware, "_has_torch", lambda: pytest.fail("torch must stay out of the server")
    )
    asked = _helper_says(monkeypatch, (0, 'a warning\nTORCH ["2.14.0+cu130", true, 1, false]\n'))
    assert hardware.get_device() == hardware.DeviceType.CUDA
    hardware.confirm_torch_in_background()
    hardware._confirm_thread.join(30)
    # The page asks again each second and each training start waits for the answer: one helper is enough.
    first = hardware._confirm_thread
    hardware.confirm_torch_in_background()
    hardware.confirm_torch()
    assert hardware._confirm_thread is first and len(asked) == 1
    assert hardware.get_device() == hardware.DeviceType.CUDA and not hardware.CHAT_ONLY


@pytest.mark.parametrize(
    "code, out",
    [
        (1, ""),
        (0, ""),
        (0, "TORCH nonsense"),
        (0, 'TORCH ["2.14.0+cu130", false, 0, false]'),
        (0, 'TORCH ["2.13.0+cu130", true, 1, false]'),
        (1, 'TORCH ["2.14.0+cu130", true, 1, false]'),
    ],
)
def test_the_server_asks_torch_itself_when_the_helper_disagrees(installed, monkeypatch, code, out):
    installed("2.14.0+cu130", CUDA, [CARD])
    _helper_says(monkeypatch, (code, out))
    loaded = []
    monkeypatch.setattr(hardware, "_has_torch", lambda: loaded.append(1) or True)
    hardware.confirm_torch()
    assert loaded == [1]


def test_the_helper_ignores_files_in_the_folder_the_server_was_started_from(monkeypatch, tmp_path):
    installed_here, started_from = tmp_path / "site", tmp_path / "project"
    installed_here.mkdir()
    started_from.mkdir()
    (installed_here / "torch.py").write_text(
        "from types import SimpleNamespace\n"
        "__version__ = '2.14.0+cu130'\n"
        "cuda = SimpleNamespace(is_available = lambda: True, device_count = lambda: 1)\n"
    )
    for name in ("json.py", "torch.py"):
        (started_from / name).write_text("raise SystemExit('ran a file of the user')")
    monkeypatch.setenv("PYTHONPATH", str(installed_here))
    monkeypatch.chdir(started_from)
    facts = SimpleNamespace(
        __version__ = "2.14.0+cu130", cuda = SimpleNamespace(device_count = lambda: 1)
    )
    assert torch_facts.torch_agrees_in_a_helper(facts)


def test_video_loads_torch_even_while_a_helper_is_asked(installed, monkeypatch):
    installed("2.14.0+cu130", CUDA, [CARD])
    answer, loaded = threading.Event(), threading.Event()

    def run(*_, **__):
        answer.wait(30)
        return SimpleNamespace(returncode = 0, stdout = 'TORCH ["2.14.0+cu130", true, 1, false]')

    monkeypatch.setattr(torch_facts.subprocess, "run", run)
    monkeypatch.setattr(hardware, "_has_torch", lambda: loaded.set() or answer.wait(30))
    hardware.confirm_torch_in_background()
    helper = hardware._confirm_thread
    hardware.confirm_torch_in_background(load = True)
    video = hardware._confirm_thread
    hardware.confirm_torch_in_background(load = True)
    assert loaded.wait(30)
    assert video is hardware._confirm_thread is not helper
    answer.set()
    helper.join(30)
    video.join(30)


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
