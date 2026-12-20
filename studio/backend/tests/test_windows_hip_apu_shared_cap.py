# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows HIP on a Strix Halo (gfx1151, 512 MiB BIOS carve-out, 128 GB): HIP reads 100575 MiB free
and Auto planned Inkling-2-Mini / NemoChonk / Qwen4-35B-A3B at -c 1048576, but WDDM refuses the first
submission (PAL result -5, a sticky "unspecified launch failure") once the adapter's Shared Usage
passes about two thirds of SharedSystemMemory (104159 MiB here). The torch probe now plans to that."""

from __future__ import annotations

import sys
import types

import pytest

import core.inference.llama_cpp as lc
from core.inference.llama_cpp import LlamaCppBackend

MIB = 1024 * 1024
SHARED = 104_159
DEDICATED = 512
HIP_FREE = 100_575
HOST_AVAIL = 115_836
IDLE_USED = 300


@pytest.fixture
def win_apu(monkeypatch):
    from utils.hardware import gpu_query
    import utils.hardware.hardware as hw

    state = {
        "records": {
            0xA83B: {
                "name": "AMD Radeon(TM) 8060S Graphics",
                "gfx": "gfx1151",
                "dedicated_memory_bytes": DEDICATED * MIB,
                "shared_memory_bytes": SHARED * MIB,
            }
        },
        "used": IDLE_USED * MIB,
    }
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.delenv(lc._WINDOWS_HIP_SHARED_CAP_ENV, raising = False)
    monkeypatch.setattr(gpu_query, "enabled", lambda: False)
    monkeypatch.setattr(LlamaCppBackend, "_WINDOWS_HIP_SHARED_CAP_FREE", None)
    monkeypatch.setattr(
        hw,
        "_windows_amd_adapter_records_by_luid",
        lambda vendor_id_filter = 0x1002, *, distinguish_failure = False: state["records"],
    )
    monkeypatch.setattr(
        LlamaCppBackend,
        "_windows_apu_gpu_used_bytes",
        staticmethod(lambda: None if state["used"] is None else float(state["used"])),
    )
    return state


def _cap(used_mib = IDLE_USED, share = lc._WINDOWS_HIP_SHARED_CAP_SHARE):
    return DEDICATED + int(SHARED * MIB * share) // MIB - used_mib


def test_share_parser(monkeypatch):
    assert lc._windows_hip_shared_cap_share({}) == 0.64
    for off in ("0", "off", "False", "no", "disabled"):
        assert lc._windows_hip_shared_cap_share({lc._WINDOWS_HIP_SHARED_CAP_ENV: off}) is None
    assert lc._windows_hip_shared_cap_share({lc._WINDOWS_HIP_SHARED_CAP_ENV: "0.5"}) == 0.5
    for bad in ("1.5", "-1", "abc"):
        assert lc._windows_hip_shared_cap_share({lc._WINDOWS_HIP_SHARED_CAP_ENV: bad}) == 0.64


def test_cap_is_dedicated_plus_share_of_shared_less_usage(win_apu):
    got = LlamaCppBackend._windows_hip_apu_shared_cap_free_mib()
    assert abs(got - _cap()) <= 1
    # The measured ceiling: every passing launch peaked at <= 67819 MiB of Shared Usage.
    assert got + IDLE_USED <= 67_819


def test_other_processes_usage_counts(win_apu):
    win_apu["used"] = 24_000 * MIB  # a second server holding ~24 GB made 524288 fail too
    assert abs(LlamaCppBackend._windows_hip_apu_shared_cap_free_mib() - _cap(24_000)) <= 1


@pytest.mark.parametrize(
    "case", ["off", "linux", "no_shared", "two_adapters", "no_usage", "no_records"]
)
def test_declines(win_apu, monkeypatch, case):
    if case == "off":
        monkeypatch.setenv(lc._WINDOWS_HIP_SHARED_CAP_ENV, "off")
    elif case == "linux":
        monkeypatch.setattr(lc.sys, "platform", "linux")
    elif case == "no_shared":
        win_apu["records"][0xA83B].pop("shared_memory_bytes")
    elif case == "two_adapters":
        win_apu["records"][0x1] = dict(win_apu["records"][0xA83B])
    elif case == "no_usage":
        win_apu["used"] = None
    elif case == "no_records":
        win_apu["records"] = None
    assert LlamaCppBackend._windows_hip_apu_shared_cap_free_mib() is None


def _probe(monkeypatch, cap_mib):
    import utils.hardware as hardware

    torch = types.SimpleNamespace(
        __version__ = "2.11.0+rocm7.14",
        version = types.SimpleNamespace(hip = "7.14"),
        cuda = types.SimpleNamespace(
            is_available = lambda: True, mem_get_info = object(), device_count = lambda: 1
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    B = LlamaCppBackend
    monkeypatch.setattr(B, "_resolve_visible_physical_ids", staticmethod(lambda: None))
    monkeypatch.setattr(B, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: {0}))
    monkeypatch.setattr(B, "_integrated_cuda_gpu_ids", staticmethod(lambda: set()))
    monkeypatch.setattr(B, "_rocm_arch_gate_keep", staticmethod(lambda *a, **k: (lambda _i: True)))
    monkeypatch.setattr(B, "_available_system_memory_mib", staticmethod(lambda: HOST_AVAIL))
    monkeypatch.setattr(B, "_windows_apu_carve_out_free_mib", staticmethod(lambda: 0))
    monkeypatch.setattr(B, "_windows_hip_apu_shared_cap_free_mib", staticmethod(lambda: cap_mib))
    monkeypatch.setattr(
        hardware, "trusted_mem_get_info", lambda ordinal = 0: (HIP_FREE * MIB, HIP_FREE * MIB)
    )
    return B._get_gpu_memory_torch(r"C:\llama\llama-server.exe", True)


def test_torch_probe_plans_to_the_cap(monkeypatch):
    rows = _probe(monkeypatch, 66_000)
    assert rows == [(0, lc._apply_igpu_host_reserve_mib(66_000, True), 0)]


def test_torch_probe_unchanged_without_a_cap(monkeypatch):
    rows = _probe(monkeypatch, None)
    assert rows == [(0, lc._apply_igpu_host_reserve_mib(HIP_FREE, True), 0)]


def test_torch_probe_keeps_a_lower_reading(monkeypatch):
    # A cap above the free reading never raises it.
    rows = _probe(monkeypatch, 200_000)
    assert rows == [(0, lc._apply_igpu_host_reserve_mib(HIP_FREE, True), 0)]


def test_registry_reads_shared_system_memory(monkeypatch):
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_rocm_windows_vram_7072 as t7072
    import utils.hardware.hardware as hw

    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    rec = {
        **t7072.AMD_RECORD,
        "DedicatedVideoMemory": DEDICATED * MIB,
        "SharedSystemMemory": SHARED * MIB,
    }
    monkeypatch.setitem(
        sys.modules, "winreg", t7072._fake_winreg({"{bbbbbbbb-0000-0000-0000-000000000000}": rec})
    )
    got = hw._windows_amd_adapter_records_by_luid()
    assert got[0x14CF5]["shared_memory_bytes"] == SHARED * MIB
    assert got[0x14CF5]["dedicated_memory_bytes"] == DEDICATED * MIB
    # A zero or unreadable value is no reading.
    rec["SharedSystemMemory"] = 0
    monkeypatch.setitem(
        sys.modules, "winreg", t7072._fake_winreg({"{bbbbbbbb-0000-0000-0000-000000000000}": rec})
    )
    assert "shared_memory_bytes" not in hw._windows_amd_adapter_records_by_luid()[0x14CF5]


@pytest.fixture
def hip_apu(monkeypatch):
    B = LlamaCppBackend
    monkeypatch.setattr(lc.sys, "platform", "win32")
    monkeypatch.delenv(lc._WINDOWS_HIP_APU_AUTO_CTX_ENV, raising = False)
    state = {"vulkan": False, "backends": frozenset({"cpu", "hip"}), "unified": {0}}
    monkeypatch.setattr(B, "_is_vulkan_backend", staticmethod(lambda b = None: state["vulkan"]))
    monkeypatch.setattr(
        B, "_installed_ggml_backends", staticmethod(lambda b = None: state["backends"])
    )
    monkeypatch.setattr(
        B, "_rocm_unified_memory_gpu_ids", staticmethod(lambda: set(state["unified"]))
    )
    return state


def test_auto_ctx_cap_scope(hip_apu, monkeypatch):
    assert lc._windows_hip_apu_auto_ctx_cap("llama-server.exe") == 262144
    assert (
        lc._windows_hip_apu_auto_ctx_cap("x", env = {lc._WINDOWS_HIP_APU_AUTO_CTX_ENV: "131072"})
        == 131072
    )
    assert (
        lc._windows_hip_apu_auto_ctx_cap("x", env = {lc._WINDOWS_HIP_APU_AUTO_CTX_ENV: "junk"})
        == 262144
    )
    for off in ("off", "0", "no"):
        assert (
            lc._windows_hip_apu_auto_ctx_cap("x", env = {lc._WINDOWS_HIP_APU_AUTO_CTX_ENV: off})
            is None
        )
    hip_apu["vulkan"] = True
    assert lc._windows_hip_apu_auto_ctx_cap("x") is None
    hip_apu["vulkan"] = False
    hip_apu["backends"] = frozenset({"cpu", "cuda"})
    assert lc._windows_hip_apu_auto_ctx_cap("x") is None
    hip_apu["backends"] = frozenset({"cpu", "hip"})
    hip_apu["unified"] = set()
    assert lc._windows_hip_apu_auto_ctx_cap("x") is None
    hip_apu["unified"] = {0}
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert lc._windows_hip_apu_auto_ctx_cap("x") is None


def _auto_ctx(
    tmp_path,
    monkeypatch,
    n_ctx = 0,
):
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import test_dsv41_measured_auto_sizing as m

    monkeypatch.setattr(LlamaCppBackend, "_INTEGRATED_CUDA_IDS", {})
    monkeypatch.setattr(lc, "_kv_host_fallback_available", lambda _binary, env = None: True)
    monkeypatch.setattr(
        LlamaCppBackend, "_total_system_memory_mib", staticmethod(lambda: 128 * 1024)
    )
    cmd, _b = m._auto(
        tmp_path,
        vulkan = False,
        memory = [(0, 101_668, 0)],
        ram_gib = 120,
        integrated_cuda = False,
        n_ctx = n_ctx,
    )
    return int(cmd[cmd.index("-c") + 1])


# The load path on this (Linux) test host: the scope is covered above, the wiring here.
def _cap_to(monkeypatch, cap):
    monkeypatch.setattr(lc, "_windows_hip_apu_auto_ctx_cap", lambda binary, env = None: cap)


def test_auto_plan_stops_at_the_cap(tmp_path, monkeypatch):
    _cap_to(monkeypatch, 262144)
    assert _auto_ctx(tmp_path, monkeypatch) == 262144


def test_auto_plan_without_the_cap_goes_higher(tmp_path, monkeypatch):
    _cap_to(monkeypatch, None)
    assert _auto_ctx(tmp_path, monkeypatch) > 262144


def test_explicit_context_is_never_capped(tmp_path, monkeypatch):
    _cap_to(monkeypatch, 262144)
    assert _auto_ctx(tmp_path, monkeypatch, n_ctx = 524288) == 524288
