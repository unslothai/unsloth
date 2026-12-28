# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_llama_cpp_placement import (  # noqa: E402
    LlamaCppBackend,
    _backend_non_vulkan,
    _launch,
)

from core.inference import gpu_memory_squeeze as gms  # noqa: E402

MIB = 1024 * 1024
NVIDIA = "luid_0x00000000_0x0001A2B3_phys_0"
IGPU = "luid_0x00000000_0x00009999_phys_0"
BUSY = [{"id": 0, "is_processing": True}]
IDLE = [{"id": 0, "is_processing": False}]


def _use(shared, others):
    return gms.CardUse(shared * MIB, others * MIB)


def _monitor(
    uses,
    slots = BUSY,
    free = 22,
    **kwargs,
):
    readings = iter(uses)
    asked = []
    monitor = gms.MemorySqueezeMonitor(
        gpu_ids = [0],
        read_use = lambda: next(readings),
        read_slots = lambda: slots,
        alive = lambda: True,
        free_mib = lambda ids: asked.append(ids) or free,
        **kwargs,
    )
    monitor.asked = asked
    return monitor


# Measured on an RTX 5090 (Qwen4, 1 GiB program after the start): 528 MiB in RAM alone, 976 beside it, 528 after.
ALONE, BESIDE = _use(528, 700), _use(976, 1750)


def test_a_late_program_is_told_after_30_seconds_of_work_and_forgotten_when_it_ends():
    monitor = _monitor([ALONE, BESIDE, BESIDE, BESIDE, BESIDE, ALONE])
    said = []
    for _ in range(6):
        monitor.step()
        said.append(monitor.squeezed)
    assert said == [False, False, False, True, True, False]


def test_a_short_squeeze_is_not_told():
    monitor = _monitor([ALONE, BESIDE, BESIDE, ALONE, BESIDE, BESIDE])
    for _ in range(6):
        monitor.step()
    assert monitor.squeezed is False


@pytest.mark.parametrize(
    "uses, slots, free",
    [
        # Nobody waits for an idle server.
        ([ALONE] + [BESIDE] * 6, IDLE, 22),
        # The server's own growth, for example a first picture, is no other program.
        ([ALONE] + [_use(1400, 700)] * 6, BUSY, 22),
        # A program that found room moved nothing out.
        ([ALONE] + [_use(528, 5000)] * 6, BUSY, 22),
        ([ALONE] + [BESIDE] * 6, BUSY, 9000),
        # A program that ran before the load is part of the plan.
        ([_use(528, 1750)] * 7, BUSY, 22),
    ],
)
def test_no_notice(uses, slots, free):
    monitor = _monitor(uses, slots, free)
    for _ in uses:
        monitor.step()
    assert monitor.squeezed is False


def test_a_program_that_ends_and_starts_again_counts():
    monitor = _monitor([BESIDE, ALONE, BESIDE, BESIDE, BESIDE])
    for _ in range(5):
        monitor.step()
    assert monitor.squeezed is True


def test_the_card_is_asked_only_when_the_counters_say_so():
    monitor = _monitor([ALONE] * 5)
    for _ in range(5):
        monitor.step()
    assert monitor.asked == []


def test_the_counters_of_other_cards_and_of_studio_are_left_out():
    dedicated = [
        (f"pid_10_{NVIDIA}", 30_000 * MIB),
        (f"pid_11_{NVIDIA}", 900 * MIB),
        (f"pid_12_{NVIDIA}", 4000 * MIB),
        (f"pid_11_{IGPU}", 700 * MIB),
        ("_total", 1.0),
    ]
    shared = [
        (f"pid_10_{NVIDIA}", 528 * MIB),
        (f"pid_10_{IGPU}", 64 * MIB),
        (f"pid_11_{NVIDIA}", 90 * MIB),
    ]
    assert gms.card_use(dedicated, shared, 10, [12]) == _use(528, 900)
    assert gms.card_use(dedicated, shared, 99, []) is None


def test_the_watch_ends_when_the_counters_are_missing_or_the_model_is_gone():
    failing = _monitor([None] * 10, interval_s = 0.0)
    failing.run()
    gone = _monitor([])
    gone._alive = lambda: False
    gone.run()
    assert not failing.squeezed and not gone.squeezed


@pytest.mark.parametrize(
    "kwargs, watch",
    [
        (dict(platform = "win32", backends = {"cuda", "cpu"}), True),
        (dict(platform = "win32", backends = {"cuda"}, cpu_only = True), False),
        (dict(platform = "win32", backends = {"vulkan"}), False),
        (dict(platform = "win32", backends = {"cuda", "hip"}), False),
        (dict(platform = "linux", backends = {"cuda"}), False),
        (dict(platform = "win32", backends = {"cuda"}, env = {gms.SQUEEZE_NOTICE_ENV: "0"}), False),
    ],
)
def test_should_watch(kwargs, watch):
    kwargs.setdefault("env", {})
    assert gms.should_watch(**kwargs) is watch


def test_the_counter_path_names_the_set(monkeypatch):
    from utils.hardware import hardware as hw

    asked = []

    class _Pdh:
        def PdhOpenQueryW(self, *args):
            return 0

        def PdhAddEnglishCounterW(self, query, path, *args):
            asked.append(path)
            return 0

        def PdhCollectQueryData(self, query):
            return 0

        def PdhCloseQuery(self, query):
            return 0

    monkeypatch.setattr(hw, "_rocm_windows_pdh", _Pdh)
    monkeypatch.setattr(hw, "_rocm_windows_pdh_samples", lambda pdh, counter: [("a", 1.0)])
    hw._windows_gpu_memory_samples("Shared Usage", counter_set = "GPU Process Memory")
    hw._windows_gpu_memory_samples("Shared Usage")
    assert asked == [
        "\\GPU Process Memory(*)\\Shared Usage",
        "\\GPU Adapter Memory(*)\\Shared Usage",
    ]


@pytest.mark.parametrize("platform, watched", [("win32", True), ("linux", False)])
def test_a_load_starts_the_watch_on_windows_only(tmp_path, monkeypatch, platform, watched):
    backend, gguf = _backend_non_vulkan(tmp_path, memory = [(0, 20_000, 24_000)])
    backend._select_gpus = lambda *args, **kwargs: ([0], False)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(
        LlamaCppBackend,
        "_installed_ggml_backends",
        staticmethod(lambda binary = None: frozenset({"cuda", "cpu"})),
    )
    monkeypatch.setattr(gms.MemorySqueezeMonitor, "start", lambda self: self)
    _launch(backend, gguf)
    assert (backend._memory_squeeze_monitor is not None) is watched
    assert backend.gpu_memory_squeezed is (False if watched else None)
