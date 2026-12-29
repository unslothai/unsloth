# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load that plans again waits once for the last server's memory; every pass still reads the cards."""

from __future__ import annotations

import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _launch_plan_harness as H  # noqa: E402

from core.inference import llama_cpp as L  # noqa: E402
from utils import gpu_memory_events  # noqa: E402

pytestmark = pytest.mark.xdist_group("replanning_waits_once")

TWO = H.PROFILES["rtx4090+rtx3090"]
SPILL = H.PROFILES["rtx4070tis+rtx3060"]
FIRST = "NVIDIA GeForce RTX 4090|24564|%d|8.9|595.99|13.2|4|16|16"
SECOND = "NVIDIA GeForce RTX 3090|24576|%d|8.6"
FREE_MIB = (22000, 20000, 14000)
PROFILES = {
    "switch": {**TWO, "last_stop_s": 2},
    "spill": {**SPILL, "last_stop_s": 2},
    "spill_cold": SPILL,
}
for _free in FREE_MIB:
    _cards = {"FAKE_GPU": FIRST % _free, "FAKE_GPU2": SECOND % _free}
    PROFILES[f"small_{_free}"] = {**TWO, "free_mib": _free, "second_gpu": SECOND % _free}
    PROFILES[f"shrinks_{_free}"] = {**PROFILES["switch"], "second_pass_env": _cards}

AMD_FREE_MIB = 15000
PROFILES |= {
    "failed": {"last_stop_s": 2, "first_start_fails": True},
    "failed_late": {
        "last_stop_s": 2,
        "first_start_fails": True,
        "after_failed_env": {
            "FAKE_GPU": "AMD Radeon RX 7900 XTX|24456|%d|0.0|0|0|4|16|16" % AMD_FREE_MIB
        },
    },
    "amd_small": {"free_mib": AMD_FREE_MIB},
}

CELL = "cuda-linux|%s|v%d|g4|r64|%s"
DENSE, MOE = "qwen38_27b_q4kxl", "gemma4_26b_a4b_q4kxl"
IQ3 = "qwen4_35b_a3b_iq3xxs"


@pytest.fixture(scope = "module")
def plans(tmp_path_factory):
    cells = [CELL % (m, 24, p) for m in (DENSE, MOE) for p in ("rtx4090+rtx3090", *PROFILES)]
    cells = [c for c in cells if "spill" not in c]
    cells += [CELL % (IQ3, 16, p) for p in ("spill", "spill_cold")]
    cells += [CELL % (DENSE, 24, p) for p in ("failed", "auto")]
    (got,) = H.plan_variants(
        tmp_path_factory.mktemp("replanning"), [(cells, {})], profiles = PROFILES
    )
    return {tuple(cid.split("|")[i] for i in (1, -1)): row for cid, row in got.items()}


@pytest.fixture(scope = "module")
def other_plans(tmp_path_factory):
    """Windows and AMD, by (group, profile)."""
    names = {
        "cuda-win": ("rtx4090+rtx3090", "switch"),
        "rocm-linux": ("auto", "failed", "failed_late", "amd_small"),
        "rocm-win": ("auto", "failed", "failed_late", "amd_small"),
        "vulkan-linux": ("auto", "failed", "failed_late", "amd_small"),
    }
    cells = [f"{g}|{DENSE}|v24|g4|r64|{p}" for g, profiles in names.items() for p in profiles]
    (got,) = H.plan_variants(tmp_path_factory.mktemp("others"), [(cells, {})], profiles = PROFILES)
    return {tuple(cid.split("|")[i] for i in (0, -1)): row for cid, row in got.items()}


def _launch(row):
    env = {k: v for k, v in row[0]["env_added"].items() if not k.startswith("FAKE_")}
    return row[2], env


@pytest.mark.parametrize(
    "key, cold",
    [
        ((DENSE, "switch"), "rtx4090+rtx3090"),
        ((MOE, "switch"), "rtx4090+rtx3090"),
        ((IQ3, "spill"), "spill_cold"),
    ],
)
def test_only_the_first_pass_waits_and_the_launch_is_the_same(plans, key, cold):
    assert plans[key][0]["vram_waits"] == [1]
    assert _launch(plans[key]) == _launch(plans[key[0], cold])


@pytest.mark.parametrize("free", FREE_MIB)
def test_memory_that_shrinks_between_two_passes_is_planned_for(plans, free):
    """Another program takes memory behind the first pass: the launch is the one for what is left."""
    ample, shrunk, small = (plans[DENSE, p] for p in ("switch", f"shrinks_{free}", f"small_{free}"))
    assert shrunk[0]["vram_waits"] == [1]
    assert _launch(shrunk) == _launch(small) != _launch(ample)


def test_a_failed_start_is_waited_for_and_the_launch_is_the_same(plans):
    assert plans[DENSE, "failed"][0]["vram_waits"] == [1, 2]
    assert _launch(plans[DENSE, "failed"]) == _launch(plans[DENSE, "auto"])


def test_windows_waits_in_every_pass(other_plans):
    """It gives memory back late, and two equal readings alone do not show that it did."""
    waits = other_plans["cuda-win", "switch"][0]["vram_waits"]
    assert waits == list(range(1, len(waits) + 1)) and len(waits) > 1
    assert _launch(other_plans["cuda-win", "switch"]) == _launch(
        other_plans["cuda-win", "rtx4090+rtx3090"]
    )


@pytest.mark.parametrize("group", ["rocm-linux", "rocm-win", "vulkan-linux"])
def test_an_amd_plan_after_a_failed_start_reads_the_card_again(other_plans, group):
    failed, late, small, plain = (
        other_plans[group, p] for p in ("failed", "failed_late", "amd_small", "auto")
    )
    assert failed[0]["vram_waits"] == late[0]["vram_waits"] == [1, 2]
    assert _launch(failed) == _launch(plain) != _launch(small)
    assert _launch(late) == _launch(small)


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(L.time, "monotonic", lambda: now[0])
    return now


def _settle(binary = "server"):
    L._LOAD_PROBE_STATE.vram_settled = L.time.monotonic(), binary, gpu_memory_events.generation()


def _next_pass(during = lambda: None):
    idle_at = gpu_memory_events.generation()
    during()
    L.LlamaCppBackend(manages_processes = False)._kill_process()
    L._begin_plan_pass(idle_at)


def test_the_wait_holds_for_the_same_load_and_program_for_three_seconds(clock):
    with L._load_probe_memo_scope():
        assert not L._vram_settled("server")
        _settle()
        clock[0] += 2.9
        _next_pass()
        assert L._vram_settled("server") and not L._vram_settled("another")
        # Not from the pass that skipped the wait, but from the wait itself.
        clock[0] += 0.2
        assert not L._vram_settled("server")
        _settle()
    assert not L._vram_settled("server")
    with L._load_probe_memo_scope():
        assert not L._vram_settled("server")


def _event():
    gpu_memory_events.invalidate_gpu_memory("a start or stop")


@pytest.mark.parametrize("when", ["before", "during", "after", "stopped here"])
def test_nothing_read_before_a_start_or_stop_is_used_after_it(clock, when):
    """before, during, after: the moment the next pass begins; the last: it found a server to stop."""
    with L._load_probe_memo_scope():
        L._arm_load_probe_memo()
        for kind in ("devices", "vulkan", "hip_list_devices"):
            L._load_probe_memo_put(kind, "server", ["read"])
        _settle()
        _next_pass()
        assert L._vram_settled("server")
        assert L._load_probe_memo_get("vulkan", "server") == ["read"]

        if when == "before":
            _event()
        if when == "stopped here":
            L._begin_plan_pass(None)
        else:
            _next_pass(_event if when == "during" else lambda: None)
        if when == "after":
            _event()
        assert not L._vram_settled("server")
        if when == "after":
            _next_pass()
        assert L._load_probe_memo_get("vulkan", "server") is None
        assert L._load_probe_memo_get("hip_list_devices", "server") is None
        # Names only, so not asked for again.
        assert L._load_probe_memo_get("devices", "server") == ["read"]
        L._load_probe_memo_put("vulkan", "server", ["from the wait"])
        assert L._load_probe_memo_get("vulkan", "server") is None
        L._arm_load_probe_memo()
        L._load_probe_memo_put("vulkan", "server", ["new"])
        _next_pass()
        assert L._load_probe_memo_get("vulkan", "server") == ["new"]


def _host(monkeypatch, name):
    monkeypatch.setattr(L.LlamaCppBackend, "_GPU_IDS_ARE_PCI_INDICES", name.startswith("nvidia"))
    monkeypatch.setattr(L.sys, "platform", "win32" if name.endswith("windows") else "linux")
    monkeypatch.setattr(L, "_is_wsl", lambda: name.endswith("wsl"))


@pytest.mark.parametrize(
    "readings, settled",
    [
        ([[(0, 9000)], [(0, 9010)]], True),
        ([[(0, 9000)], [(0, 4000)]], False),
        ([[(0, 9000)], []], False),
        ([[]], False),
    ],
)
def test_only_two_readings_that_agree_count_as_settled(monkeypatch, readings, settled):
    _host(monkeypatch, "nvidia-linux")
    left = list(readings)
    monkeypatch.setattr(
        L.LlamaCppBackend,
        "_get_gpu_free_memory",
        staticmethod(lambda *_a, **_k: left.pop(0) if len(left) > 1 else left[0]),
    )
    wait = L.LlamaCppBackend._wait_for_vram_settle
    # max_wait ends behind the second reading.
    got = wait(max_wait = 0.25, interval = 0.15, since_kill = time.monotonic())
    assert got is settled
    assert wait(since_kill = 0.0) is False


@pytest.mark.parametrize(
    "host", ["nvidia-linux", "nvidia-windows", "nvidia-wsl", "amd-linux", "amd-windows"]
)
@pytest.mark.parametrize(
    "baseline, free, shown",
    [
        (None, 9000, False),
        ({0: (1000, 8000.0)}, 9000, True),
        # The card that held the model is not among the readings.
        ({1: (1000, 8000.0)}, 9000, False),
    ],
)
def test_agreeing_readings_settle_late_drivers_only_if_the_memory_came_back(
    monkeypatch, host, baseline, free, shown
):
    _host(monkeypatch, host)
    monkeypatch.setattr(
        L.LlamaCppBackend, "_get_gpu_free_memory", staticmethod(lambda: [(0, free)])
    )
    got = L.LlamaCppBackend._wait_for_vram_settle(
        interval = 0.01, since_kill = time.monotonic(), baseline = baseline
    )
    assert got is (shown or host == "nvidia-linux")
