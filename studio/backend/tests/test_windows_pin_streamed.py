# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Native Windows pins streamed weights within the pin budget (WSL2 keeps its ~1 GiB cap); on Windows the budget
also stays inside the commit headroom. CPU only: the platform and the memory readings are faked."""

from __future__ import annotations

import io

import pytest

from core.inference import diffusion_memory as dm


@pytest.fixture
def host(monkeypatch):
    """128 GiB host, 100 GiB available, 90 GiB of commit headroom; no cgroup credit."""
    reading = {"total": 128 << 10, "available": 100 << 10, "commit": 90 << 10}
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: reading["total"])
    monkeypatch.setattr(dm, "_available_system_memory_mib", lambda: reading["available"])
    monkeypatch.setattr(dm, "_pin_available_mib", lambda mib: mib)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: reading["commit"])
    monkeypatch.delenv(dm.WINDOWS_PIN_STREAMED_ENV, raising = False)
    monkeypatch.delenv(dm.GROUP_OFFLOAD_PIN_ENV, raising = False)
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: True)
    return reading


def _wsl(monkeypatch, wsl: bool):
    import builtins

    real_open = builtins.open
    text = "Linux version 6.6.87.2-microsoft-standard-WSL2" if wsl else "Linux version 6.17.0-aws"
    monkeypatch.setattr(
        builtins,
        "open",
        lambda path, *a, **k: io.StringIO(text)
        if path == "/proc/version"
        else real_open(path, *a, **k),
    )


def test_native_windows_is_not_capped(host, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    assert dm._pinned_memory_capped() is False


def test_windows_rocm_keeps_the_cap(host, monkeypatch):
    import types

    monkeypatch.setattr(dm.sys, "platform", "win32")
    rocm = types.SimpleNamespace(version = types.SimpleNamespace(hip = "6.4"), __version__ = "2.9.0")
    monkeypatch.setitem(dm.sys.modules, "torch", rocm)
    assert dm._pinned_memory_capped() is True
    assert dm._streamed_pin_plan(1 << 10, 1 << 10) == (False, False)


@pytest.mark.parametrize("value", ["0", "off", "false"])
def test_kill_switch_restores_the_cap(host, monkeypatch, value):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    monkeypatch.setenv(dm.WINDOWS_PIN_STREAMED_ENV, value)
    assert dm._pinned_memory_capped() is True
    assert dm._streamed_pin_plan(20 << 10, 8 << 10) == (False, False)


def test_wsl_keeps_its_cap_and_linux_stays_uncapped(host, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "linux")
    _wsl(monkeypatch, True)
    assert dm._pinned_memory_capped() is True
    _wsl(monkeypatch, False)
    assert dm._pinned_memory_capped() is False


def test_windows_budget_is_bounded_by_the_commit_headroom(host, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    reserve = max(dm._PIN_RESERVE_MIN_MIB, int((128 << 10) * dm._PIN_RESERVE_FRACTION))
    assert dm._pin_budget_mib() == (90 << 10) - reserve
    host["commit"] = 200 << 10  # physical availability binds when it is the smaller one
    assert dm._pin_budget_mib() == (100 << 10) - reserve
    host["commit"] = 0
    assert dm._pin_budget_mib() == 0
    host["commit"] = None
    assert dm._pin_budget_mib() is None


def test_linux_budget_ignores_the_windows_reading(host, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "linux")
    host["commit"] = 0
    reserve = max(dm._PIN_RESERVE_MIN_MIB, int((128 << 10) * dm._PIN_RESERVE_FRACTION))
    assert dm._pin_budget_mib() == (100 << 10) - reserve


def test_windows_streamed_plan_pins_what_fits(host, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    assert dm._streamed_pin_plan(20 << 10, 8 << 10) == (True, True)
    # a short commit headroom pins the transformer only, then nothing
    host["commit"] = 50 << 10
    assert dm._streamed_pin_plan(20 << 10, 20 << 10) == (True, False)
    host["commit"] = 20 << 10
    assert dm._streamed_pin_plan(20 << 10, 8 << 10) == (False, False)


def test_windows_integrated_gpu_still_never_pins(host, monkeypatch):
    monkeypatch.setattr(dm.sys, "platform", "win32")
    monkeypatch.setattr(dm, "host_pinning_allowed", lambda *a, **k: False)
    assert dm._streamed_pin_plan(1 << 10, 1 << 10) == (False, False)


def test_h3_encoder_pin_gate_follows_the_budget_on_windows(host, monkeypatch):
    from core.inference import video_minimax_h3_te as te
    from core.inference import host_pinning

    monkeypatch.setattr(host_pinning, "host_pinning_allowed", lambda *a, **k: True)
    monkeypatch.setattr(dm.sys, "platform", "win32")
    assert te.h3_te_pin_allowed(8 << 30) is True
    monkeypatch.setenv(dm.WINDOWS_PIN_STREAMED_ENV, "0")
    assert te.h3_te_pin_allowed(8 << 30) is False


def test_an_unreadable_commit_headroom_does_not_pin_the_list_streamer(host, monkeypatch):
    import torch

    from core.inference import diffusion_offload_prefetch as op

    monkeypatch.setattr(dm.sys, "platform", "win32")
    host["commit"] = None  # K32GetPerformanceInfo failed
    monkeypatch.setattr(op, "_list_stream_refusal", lambda device: None)
    monkeypatch.setattr(op, "_go", lambda: type("_Go", (), {"ModuleGroup": object}))
    went_on = []
    monkeypatch.setattr(
        dm, "install_group_offload_buffer_restore", lambda: went_on.append(1) or 1 / 0
    )
    stack = torch.nn.ModuleList(torch.nn.Linear(64, 64) for _ in range(6))
    assert op.stream_module_list(stack, stack, "cuda", 2) is None
    assert not went_on, "pinning started with no readable pin budget"
