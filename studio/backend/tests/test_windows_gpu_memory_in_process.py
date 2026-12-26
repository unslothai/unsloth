# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The GPU memory in use on AMD Windows is read in-process, so a Get-Counter without an answer costs no limit."""

import sys
import types

import pytest

import core.inference.llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend as B
from utils.hardware import gpu_query
from utils.hardware import hardware as hw

MIB = 1024 * 1024
LUID = 0x14D00
ADAPTER = "luid_0x00000000_0x00014d00_phys_0"


@pytest.fixture
def silent_shell(monkeypatch):
    """Strix Halo with 512 MiB of its own, 104159 MiB shared; Get-Counter finds nothing, PDH does."""
    state = types.SimpleNamespace(
        dedicated = 400, shared = 35_600, engines = [], pdh = True, paths = [], shells = []
    )
    record = {
        "name": "AMD Radeon(TM) 8060S Graphics",
        "dedicated_memory_bytes": 512 * MIB,
        "shared_memory_bytes": 104_159 * MIB,
    }

    class Pdh:
        def PdhOpenQueryW(self, *_):
            return 0

        def PdhAddEnglishCounterW(self, _query, path, _user, ref):
            state.paths.append(path)
            ref._obj.value = len(state.paths)
            return 0 if state.pdh else 0xC0000BB8

        def PdhCollectQueryData(self, _query):
            return 0

        def PdhCloseQuery(self, _query):
            return 0

    def samples(_pdh, counter):
        path = state.paths[counter.value - 1]
        if "GPU Engine" in path:
            return state.engines
        if "Total Committed" in path:
            return [(ADAPTER, float((state.dedicated + state.shared) * MIB))]
        return [(ADAPTER, float((state.shared if "Shared" in path else state.dedicated) * MIB))]

    def shell(argv, **_):
        state.shells.append(argv[-1])
        return types.SimpleNamespace(returncode = 0, stdout = "__NONE__\n", stderr = "")

    monkeypatch.delenv(hw._WINDOWS_GPU_PDH_ENV, raising = False)
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.setattr(hw, "_rocm_windows_pdh", Pdh)
    monkeypatch.setattr(hw, "_rocm_windows_pdh_samples", samples)
    monkeypatch.setattr(hw, "_rocm_win_pdh_queries", {})
    monkeypatch.setattr(hw.time, "sleep", lambda _s: None)
    monkeypatch.setattr(hw.subprocess, "run", shell)
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda vendor = 0x1002, *, distinguish_failure = False: (
            {LUID: record} if vendor == 0x1002 else {}
        ),
    )
    monkeypatch.setattr(gpu_query, "enabled", lambda: False)
    monkeypatch.setattr(B, "_WINDOWS_HIP_SHARED_CAP_FREE", None)
    return state


def _room(used_mib):
    return 512 + int(104_159 * MIB * lc._WINDOWS_HIP_SHARED_CAP_SHARE) // MIB - used_mib


def test_the_memory_in_use_is_read_without_powershell(silent_shell):
    assert hw._rocm_windows_perf_counter_vram_by_adapter() == [(ADAPTER, 400.0 * MIB)]
    assert hw._rocm_windows_perf_counter_vram_by_adapter("Shared Usage") == [
        (ADAPTER, 35_600.0 * MIB)
    ]
    assert silent_shell.shells == []


def test_the_plan_leaves_out_what_a_loaded_model_holds(silent_shell, monkeypatch):
    assert B._windows_hip_apu_shared_cap_free_mib() == _room(36_000)
    monkeypatch.setenv(hw._WINDOWS_GPU_PDH_ENV, "0")
    assert B._windows_hip_apu_shared_cap_free_mib() is None  # Get-Counter alone: no limit at all
    assert silent_shell.shells


def test_a_model_that_sits_in_shared_memory_alone_counts(silent_shell):
    silent_shell.dedicated, silent_shell.shared = 32, 35_968
    assert B._windows_hip_apu_shared_cap_free_mib() == _room(36_000)
    silent_shell.dedicated, silent_shell.shared = 9, 3
    assert B._windows_hip_apu_shared_cap_free_mib() == _room(64)


def test_shared_memory_from_get_counter_joins_the_in_process_reading(silent_shell, monkeypatch):
    names = ADAPTER.replace("14d00", "14D00")
    monkeypatch.setattr(
        hw,
        "_windows_gpu_memory_samples",
        lambda counter: [(names, 400.0 * MIB)] if counter == "Dedicated Usage" else None,
    )
    out = types.SimpleNamespace(returncode = 0, stdout = f"{ADAPTER}|{1000 * MIB}\n", stderr = "")
    monkeypatch.setattr(hw.subprocess, "run", lambda *_a, **_k: out)
    assert hw._rocm_windows_unified_used_bytes() == 1400.0 * MIB


def test_the_3d_load_is_read_too_and_outlives_a_prune(silent_shell):
    silent_shell.engines = [(f"pid_7_{ADAPTER}_eng_0_engtype_3D", 40.5)]
    assert hw._rocm_windows_perf_counter_gpu_util_pct() == 40.5
    hw._rocm_windows_pdh_prune({LUID})
    assert list(hw._rocm_win_pdh_queries) == [hw._ALL_3D_ENGINES]
    assert silent_shell.shells == []


@pytest.mark.parametrize("off", [False, True])
def test_powershell_still_answers_when_pdh_does_not(silent_shell, monkeypatch, off):
    silent_shell.pdh = off
    if off:
        monkeypatch.setenv(hw._WINDOWS_GPU_PDH_ENV, "off")
    out = types.SimpleNamespace(returncode = 0, stdout = f"{ADAPTER}|1048576\n", stderr = "")
    monkeypatch.setattr(hw.subprocess, "run", lambda *_a, **_k: out)
    assert hw._rocm_windows_perf_counter_vram_by_adapter() == [(ADAPTER, float(MIB))]


@pytest.mark.skipif(sys.platform != "win32", reason = "Windows")
def test_real_windows_knows_the_counters_by_their_english_names():
    assert hw._windows_gpu_memory_samples("Dedicated Usage") is not None
    assert hw._windows_gpu_memory_samples("No such counter") is None
