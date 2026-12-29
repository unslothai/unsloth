# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys

import pytest

from core.inference import llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend as B

MIB = 1024 * 1024
VK_TOTAL, VK_ROW, FIXED = 114507, 107820, 98126
DESKTOP = {"Dedicated Usage": 1035, "Shared Usage": 101, "Total Committed": 1488}
TWO_IDLE = {"Dedicated Usage": 1120, "Shared Usage": 176, "Total Committed": 50070}


@pytest.fixture
def amd_windows(monkeypatch):
    import utils.hardware.hardware as hw

    state = {
        "records": {0x14D00: {"dedicated_memory_bytes": FIXED * MIB}},
        "read": dict(DESKTOP),
        "asked": [],
        "own": FIXED,
        "modified": 0,
        "commit": (50000, 60000),
    }
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.delenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, raising = False)
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda vendor_id_filter = 0x1002, *, distinguish_failure = False: state["records"],
    )

    def _read(luid, names = ("Dedicated Usage", "Shared Usage")):
        state["asked"].append((luid, names))
        return None if state["read"] is None else sum(state["read"][n] for n in names) * MIB

    monkeypatch.setattr(hw, "_rocm_windows_adapter_memory_bytes", _read)
    monkeypatch.setattr(
        hw,
        "_rocm_windows_perf_counter_vram_by_adapter",
        lambda counter = "Dedicated Usage": [
            ("luid_0x00000000_0x00014D00_phys_0", float(state["read"][counter] * MIB))
        ],
    )
    monkeypatch.setattr(
        B,
        "_run_vulkan_probe",
        staticmethod(
            lambda binary = None: [
                {"index": 0, "name": "AMD Radeon(TM) 8060S Graphics", "total_mib": VK_TOTAL}
            ]
        ),
    )
    monkeypatch.setattr(B, "_other_servers_running", lambda self: state.get("others", False))
    monkeypatch.setattr(B, "_total_system_memory_mib", staticmethod(lambda: 32538))
    own = staticmethod(lambda *a, **k: state["own"] * MIB)
    monkeypatch.setattr(B, "_igpu_dedicated_memory_bytes", own)
    monkeypatch.setattr(hw, "_windows_modified_ram_bytes", lambda: state["modified"] * MIB)
    monkeypatch.setattr(lc, "_windows_host_commit_headroom_mib", lambda: state["commit"][0])
    monkeypatch.setattr(
        lc, "_windows_pagefile_state", lambda: lc._WindowsPagefile("system", state["commit"][1])
    )
    return state


def _net(
    rows,
    *,
    vulkan = True,
    moe_mib = 0,
):
    backend = B.__new__(B)
    return backend._net_of_windows_amd_others(rows, None, vulkan, moe_gpu_bytes = moe_mib * MIB)


def test_strix_halo_counts_two_idle_servers(amd_windows):
    assert _net([(0, VK_ROW, 0)]) == ([(0, VK_ROW, 0)], 0)
    amd_windows["read"] = TWO_IDLE
    left = FIXED - 50070 + 2048
    assert _net([(0, VK_ROW, 0)]) == ([(0, left, 0)], VK_ROW - left)


@pytest.fixture
def shared_halo(amd_windows, monkeypatch):
    def pc(total_mib, ram_mib, own):
        probe = [{"index": 0, "name": "AMD Radeon(TM) 8060S Graphics", "total_mib": total_mib}]
        monkeypatch.setattr(B, "_run_vulkan_probe", staticmethod(lambda binary = None: probe))
        monkeypatch.setattr(B, "_total_system_memory_mib", staticmethod(lambda: ram_mib))
        amd_windows.update(own = own, commit = (116293, 225549))

    pc(104671, 130198, 336)
    return pc


def test_a_gpu_that_mostly_shares_the_ram_stays_under_what_windows_keeps_resident(
    amd_windows, shared_halo
):
    amd_windows["read"] = {
        "Dedicated Usage": 170,
        "Shared Usage": 14763,
        "Total Committed": 15021,
    }
    rows, taken = _net([(0, 98413, 0)])
    assert rows == [(0, 336 + 85930 - 1024 - 15021, 0)] and taken == 98413 - rows[0][1]


def test_one_model_stays_under_it_too(amd_windows, shared_halo, monkeypatch):
    amd_windows["read"] = {"Dedicated Usage": 9, "Shared Usage": 497, "Total Committed": 597}
    left = 336 + 85930 - 1024 - 597
    assert _net([(0, 98413, 0)]) == ([(0, left, 0)], 98413 - left)
    amd_windows["read"] = None  # counters unreadable: the limit itself still holds
    assert _net([(0, 98413, 0)])[0] == [(0, left + 597, 0)]
    monkeypatch.setenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, "0")
    assert _net([(0, 98413, 0)]) == ([(0, 98413, 0)], 0)


@pytest.mark.parametrize(
    "total, ram, own",
    [
        (114573, 32538, 98126),
        (32512, 64000, 512),
        (104671, 130198, 0),
        (104671, None, 336),
        (78432, 97400, 512),
        (51712, 64000, 512),
        (25952, 31800, 512),
        (111088, 97900, 32768),
        (169695, 130198, 65536),
    ],
)
def test_one_model_keeps_its_plan_on_other_splits(amd_windows, shared_halo, total, ram, own):
    shared_halo(total, ram, own)
    free = int(total * 0.95) - 1024
    assert _net([(0, free, 0)]) == ([(0, free, 0)], 0)


@pytest.mark.parametrize("growth, left", [(60000, 50104), (0, 18000 - 3072)])
def test_the_plan_stays_within_the_commit_that_windows_can_give(amd_windows, growth, left):
    amd_windows["read"], amd_windows["commit"] = TWO_IDLE, (18000, growth)
    assert _net([(0, VK_ROW, 0)])[0] == [(0, left, 0)]


@pytest.mark.parametrize(
    "read, modified, commit, want",
    [
        (DESKTOP, 0, (50000, 60000), 2000),
        (DESKTOP, 0, (1500, 60000), 1500),
        (TWO_IDLE, 23800, (18800, 45000), 25800),
        (TWO_IDLE, 90000, (18800, 99000), 2000 + 50070 - 1120 - 176),
        (TWO_IDLE, 23800, (1500, 0), 1500),
    ],
)
def test_the_ram_of_idle_models_counts_as_free(
    amd_windows, monkeypatch, read, modified, commit, want
):
    amd_windows.update(read = read, modified = modified, commit = commit)
    monkeypatch.setattr(B, "_available_system_memory_mib", staticmethod(lambda: 2000))
    assert B.__new__(B)._unified_host_available_mib() == want


def test_strix_halo_carve_out_counts_idle_servers(amd_windows):
    used = B._windows_apu_gpu_used_bytes()
    assert used == (1035 + 101) * MIB
    amd_windows["read"] = TWO_IDLE
    assert B._windows_apu_gpu_used_bytes() == 50070 * MIB


def test_a_busy_server_keeps_the_used_reading(amd_windows):
    amd_windows["read"] = {
        "Dedicated Usage": 58573,
        "Shared Usage": 1638,
        "Total Committed": 60518,
    }
    assert B._windows_apu_gpu_used_bytes() == (58573 + 1638) * MIB


@pytest.mark.parametrize("why", ["switch", "unread", "linux", "nvidia", "two"])
def test_amd_rows_stay_as_read(amd_windows, monkeypatch, why):
    amd_windows["read"] = TWO_IDLE
    rows = [(0, VK_ROW, 0)]
    if why == "switch":
        monkeypatch.setenv(lc._WINDOWS_AMD_COUNTS_OTHERS_ENV, "0")
    if why == "unread":
        amd_windows["read"] = None
    if why == "linux":
        monkeypatch.setattr(lc.sys, "platform", "linux")
    if why == "nvidia":
        monkeypatch.setattr(
            B,
            "_run_vulkan_probe",
            staticmethod(
                lambda binary = None: [{"index": 0, "name": "NVIDIA GeForce", "total_mib": 1}]
            ),
        )
    if why == "two":
        rows = rows + [(1, 9000, 12000)]
    assert _net(rows) == (rows, 0)


def test_a_discrete_radeon_reads_dedicated_memory_of_its_own_adapter(amd_windows, monkeypatch):
    amd_windows["records"] = {
        0xA: {"dedicated_memory_bytes": 512 * MIB},
        0xB: {"dedicated_memory_bytes": 16304 * MIB},
    }
    amd_windows["read"] = {
        "Dedicated Usage": 7000,
        "Shared Usage": 20000,
        "Total Committed": 27000,
    }
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    monkeypatch.setattr(B, "_installed_ggml_backends", staticmethod(lambda binary = None: {"hip"}))
    assert _net([(0, 16200, 16304)], vulkan = False) == ([(0, 9304, 16304)], 6896)
    assert amd_windows["asked"] == [(0xB, ("Dedicated Usage",))]


@pytest.mark.parametrize("others, taken", [(False, 0), (True, 1896)])
def test_a_small_reading_counts_only_beside_a_model_of_ours(
    amd_windows, monkeypatch, others, taken
):
    amd_windows["records"] = {0xB: {"dedicated_memory_bytes": 16304 * MIB}}
    amd_windows["read"] = {
        "Dedicated Usage": 2000,
        "Shared Usage": 0,
        "Total Committed": 2000,
    }
    amd_windows["others"] = others
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    monkeypatch.setattr(B, "_installed_ggml_backends", staticmethod(lambda binary = None: {"hip"}))
    assert _net([(0, 16200, 16304)], vulkan = False)[1] == taken


@pytest.mark.parametrize("held, moe_mib, taken", [(1638, 22800, 1509), (2560, 22800, 2431)])
def test_a_spilling_moe_counts_the_desktop(amd_windows, monkeypatch, held, moe_mib, taken):
    amd_windows["records"] = {0xB: {"dedicated_memory_bytes": 16368 * MIB}}
    amd_windows["read"] = {"Dedicated Usage": held, "Shared Usage": 0, "Total Committed": held}
    amd_windows["commit"] = (6000, 0)
    monkeypatch.setattr(B, "_GPU_IDS_ARE_PCI_INDICES", False)
    monkeypatch.setattr(B, "_installed_ggml_backends", staticmethod(lambda binary = None: {"hip"}))
    row = (0, 16239, 16368)
    got = _net([row], vulkan = False, moe_mib = moe_mib)
    assert got == ([(0, 16368 - held, 16368)], taken)
    fits = 16368 - held - 1024
    assert _net([row], vulkan = False, moe_mib = fits) == ([row], 0)
    assert _net([row], vulkan = False) == ([row], 0)


def test_a_moe_on_an_integrated_gpu_ignores_the_desktop(amd_windows):
    assert _net([(0, VK_ROW, 0)], moe_mib = 200000) == ([(0, VK_ROW, 0)], 0)


# Windowed programs on the shared part: nothing left the GPU, so its own memory reads as before.
SHARED = {"Dedicated Usage": 1035, "Shared Usage": 1800, "Total Committed": 2900}


@pytest.mark.parametrize("read, want", [(DESKTOP, 11753), (SHARED, 11753), (TWO_IDLE, 3920)])
def test_paged_headroom_uses_the_memory_that_is_left(amd_windows, monkeypatch, read, want):
    amd_windows["read"] = read
    monkeypatch.setattr(lc, "_paged_load_needs_fit_headroom", lambda: True)
    row = 51128 if read is TWO_IDLE else VK_ROW
    got = B._paged_fit_headroom_mib([(0, row)], {0}, is_vulkan_backend = True)
    assert got == want


@pytest.mark.skipif(sys.platform != "win32", reason = "reads a Windows performance counter")
def test_the_modified_page_list_is_read_on_windows():
    import psutil
    from utils.hardware.hardware import _windows_modified_ram_bytes

    got = _windows_modified_ram_bytes()
    assert isinstance(got, int) and 0 <= got < psutil.virtual_memory().total
