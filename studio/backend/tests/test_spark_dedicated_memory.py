# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import types

import psutil
import pytest
import utils.hardware.hardware as hw
from core.inference.llama_cpp import LlamaCppBackend
from utils import host_memory
from utils.hardware import nvidia
from utils.paths import path_utils

GIB = 1 << 30
MIB = 1 << 20
NVIDIA = 0x10DE
LUID = 0x1_0000A5B3
STALE_LUID = 0x1_00001111

POOL_GB = 109.72
DEDICATED_GB = 62.5
RAM_GB = 63.98
RAM_FREE_GB = 44.44
CARD_USED_GB = 0.96
COMMIT_FREE_MIB = 47104


class _Spark:
    name = "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)"
    total_memory = int(POOL_GB * GIB)
    is_integrated = 1


class _DgxSpark:
    name = "NVIDIA GB10"
    total_memory = int(121.69 * GIB)
    is_integrated = 1


class _Discrete:
    name = "NVIDIA GeForce RTX 5090"
    total_memory = int(31.84 * GIB)
    is_integrated = 0


def _host(
    monkeypatch,
    props,
    *,
    system = "Windows",
    wsl = False,
    smi_total = DEDICATED_GB,
    smi_used = CARD_USED_GB,
    smi = True,
    records = None,
    counters = None,
    commit_free_mib = COMMIT_FREE_MIB,
):
    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(version = types.SimpleNamespace(hip = None))
    )
    monkeypatch.setattr(hw.platform, "system", lambda: system)
    monkeypatch.setattr(path_utils, "_is_wsl", lambda: wsl)
    monkeypatch.setattr(hw, "IS_ROCM", False)
    monkeypatch.setattr(hw, "get_device", lambda: hw.DeviceType.CUDA)
    monkeypatch.setattr(hw, "get_parent_visible_gpu_ids", lambda: [0])
    monkeypatch.setattr(
        hw,
        "_get_parent_visible_gpu_spec",
        lambda: {"raw": "0", "numeric_ids": [0], "supports_explicit_gpu_ids": True},
    )
    monkeypatch.setattr(hw, "_cuda_order_matches_smi", lambda: True)
    cuda = types.SimpleNamespace(get_device_properties = lambda _ordinal: props)
    monkeypatch.setattr(hw, "_torch_get_device_module", lambda: (cuda, "cuda"))
    monkeypatch.setattr(hw, "_torch_get_physical_gpu_count", lambda: 1)
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: types.SimpleNamespace(total = int(RAM_GB * GIB), available = int(RAM_FREE_GB * GIB)),
    )
    monkeypatch.setattr(LlamaCppBackend, "_cgroup_available_memory_mib", staticmethod(lambda: None))
    commit = (commit_free_mib, 69616) if commit_free_mib and system == "Windows" else None
    monkeypatch.setattr(host_memory, "windows_commit_mib", lambda: commit)
    asked = []

    def _records(vendor = hw._AMD_PCI_VENDOR_ID, *, distinguish_failure = False):
        asked.append(vendor)
        return dict(records or {}) if vendor == NVIDIA else {}

    monkeypatch.setattr(hw, "_windows_amd_adapter_records_by_luid", _records)

    def _samples(*names, instance = "*"):
        rows = []
        for luid, values in (counters or {}).items():
            key = f"luid_0x{luid >> 32:08x}_0x{luid & 0xFFFFFFFF:08x}"
            if instance == "*" or key in instance:
                rows += [(f"{key}_phys_0", float(values[name] * GIB)) for name in names]
        return rows

    monkeypatch.setattr(hw, "_windows_gpu_memory_samples", _samples)
    row = {
        "index": 0,
        "index_kind": "physical",
        "visible_ordinal": 0,
        "vram_used_gb": smi_used,
        "vram_total_gb": smi_total,
        "vram_utilization_pct": None,
    }
    monkeypatch.setattr(
        hw,
        "_smi_query",
        lambda *a, **k: {"available": True, "devices": [dict(row)], "index_kind": "physical"}
        if smi
        else None,
    )
    inventory = [{"index": 0, "name": props.name, "memory_total_gb": smi_total}] if smi else None
    monkeypatch.setattr(nvidia, "_query_gpu_inventory", lambda caller: inventory)
    return asked


def _inventory():
    return hw.get_backend_visible_gpu_info()["devices"][0]


def _usage():
    return hw.get_visible_gpu_utilization()["devices"][0]


SPARK_RECORD = {LUID: {"name": _Spark.name, "dedicated_memory_bytes": 64000 * MIB}}


def test_the_dedicated_memory_is_not_counted_as_ram(monkeypatch):
    _host(monkeypatch, _Spark())
    device = _inventory()
    assert device["memory_total_gb"] == POOL_GB
    assert device["vram_dedicated_gb"] == DEDICATED_GB
    assert device["shared_memory_host_backed_gb"] == round(POOL_GB - DEDICATED_GB, 2)
    assert device["shared_memory"] is device["unified_memory"] is True


def test_used_memory_is_what_is_on_the_card(monkeypatch):
    _host(monkeypatch, _Spark())
    row = _usage()
    assert row["vram_used_gb"] == CARD_USED_GB
    assert row["vram_total_gb"] == POOL_GB
    assert row["vram_utilization_pct"] == 0.9


def test_a_small_dedicated_part_does_not_hide_the_borrowed_ram(monkeypatch):
    small = type("_Small", (_Spark,), {"total_memory": int(45.39 * GIB)})
    _host(monkeypatch, small(), smi_total = 7.94, smi_used = 5.73)
    row = _usage()
    assert (row["vram_total_gb"], row["vram_used_gb"]) == (45.39, 5.73)
    assert row["vram_free_gb"] == pytest.approx(39.66)
    assert _inventory()["shared_memory_host_backed_gb"] == 37.45


def test_borrowed_ram_in_use_is_added(monkeypatch):
    counters = {LUID: {"Dedicated Usage": 62.0, "Shared Usage": 5.0}}
    _host(monkeypatch, _Spark(), smi_used = 62.0, records = SPARK_RECORD, counters = counters)
    assert _usage()["vram_used_gb"] == 67.0


def test_borrowed_ram_is_not_subtracted_twice(monkeypatch):
    small = type("_Small", (_Spark,), {"total_memory": 30 * GIB})
    counters = {LUID: {"Dedicated Usage": 2.0, "Shared Usage": 5.0}}
    _host(
        monkeypatch,
        small(),
        smi_total = 8.0,
        smi_used = 2.0,
        records = SPARK_RECORD,
        counters = counters,
        commit_free_mib = None,
    )
    memory = types.SimpleNamespace(total = 32 * GIB, available = 10 * GIB)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)
    row = _usage()
    assert (row["vram_used_gb"], row["vram_free_gb"]) == (7.0, 16.0)


@pytest.mark.parametrize(
    "commit_free_mib, free_gb",
    [
        (COMMIT_FREE_MIB, 46.0),
        (None, round(DEDICATED_GB - CARD_USED_GB + RAM_FREE_GB, 2)),
    ],
)
def test_free_memory_is_what_a_load_can_take(monkeypatch, commit_free_mib, free_gb):
    _host(monkeypatch, _Spark(), commit_free_mib = commit_free_mib)
    row = _usage()
    assert row["vram_free_gb"] == pytest.approx(free_gb, abs = 0.02)
    assert hw.device_free_vram_gb(row) == row["vram_free_gb"]


def test_the_readers_of_free_memory_use_it(monkeypatch):
    from core.inference.gpu_residency import _free_mib_by_gpu
    from core.inference.orchestrator import InferenceOrchestrator
    from core.training.parallel_plan import _gpu_rows
    from routes.inference import _visible_gpu_memory_gb
    from routes.training_vram import _free_vram_by_index

    import utils.hardware as hardware

    _host(monkeypatch, _Spark())
    monkeypatch.setattr(hardware, "get_device", lambda: hw.DeviceType.CUDA)
    assert _free_vram_by_index([_usage()]) == {0: 46.0}
    assert _visible_gpu_memory_gb() == {0: (46.0, POOL_GB)}
    assert InferenceOrchestrator._free_vram_mib() == {0: COMMIT_FREE_MIB}
    assert _free_mib_by_gpu()[0][0]["free_mib"] == COMMIT_FREE_MIB
    assert _gpu_rows()[0]["free_gb"] == 46.0


def test_the_hardware_summary_reads_the_same_free_memory(monkeypatch):
    _host(monkeypatch, _Spark())
    assert hw._context_free_cuda_memory_info(0, _Spark.total_memory) == 46 * GIB


@pytest.mark.parametrize("smi", [True, False])
def test_without_nvidia_smi_the_split_comes_from_windows(monkeypatch, smi):
    counters = {
        LUID: {"Dedicated Usage": 1.0, "Shared Usage": 0.5},
        0x2_00000001: {"Dedicated Usage": 9.0, "Shared Usage": 9.0},
    }
    records = {**SPARK_RECORD, STALE_LUID: SPARK_RECORD[LUID]}
    _host(
        monkeypatch,
        _Spark(),
        smi = smi,
        smi_total = None,
        smi_used = None,
        records = records,
        counters = counters,
    )
    device = _inventory()
    assert device["vram_dedicated_gb"] == DEDICATED_GB
    assert device["shared_memory_host_backed_gb"] == round(POOL_GB - DEDICATED_GB, 2)
    pool = {
        "index": 0,
        "visible_ordinal": 0,
        "name": _Spark.name,
        "total_gb": POOL_GB,
        "used_gb": 0.2,
    }
    monkeypatch.setattr(hw, "_torch_get_per_device_info", lambda _ids: [dict(pool)])
    for row in (_usage(), hw.get_gpu_utilization()["devices"][0]):
        assert (row["vram_used_gb"], row["vram_free_gb"]) == (1.5, 46.0)


@pytest.mark.parametrize("records", [{}, SPARK_RECORD])
def test_an_unreadable_card_is_unknown_not_the_ram_in_use(monkeypatch, records):
    _host(monkeypatch, _Spark(), smi_total = None, smi_used = None, records = records)
    row = _usage()
    assert row["vram_total_gb"] == POOL_GB
    assert row["vram_used_gb"] is row["vram_utilization_pct"] is None
    assert hw.device_free_vram_gb(row) is None


def test_wsl_sees_the_same_card(monkeypatch):
    _host(monkeypatch, _Spark(), system = "Linux", wsl = True)
    assert _inventory()["shared_memory_host_backed_gb"] == round(POOL_GB - DEDICATED_GB, 2)
    assert _usage()["vram_used_gb"] == CARD_USED_GB


@pytest.mark.parametrize("smi", [True, False])
def test_a_dgx_spark_stays_one_shared_pool(monkeypatch, smi):
    asked = _host(monkeypatch, _DgxSpark(), system = "Linux", smi = smi, smi_total = None, smi_used = None)
    device = _inventory()
    assert device["shared_memory_host_backed_gb"] == device["memory_total_gb"] == 121.69
    assert "vram_dedicated_gb" not in device
    if smi:
        row = _usage()
        assert row["vram_used_gb"] == round(RAM_GB - RAM_FREE_GB, 2)
        assert "vram_free_gb" not in row and "vram_dedicated_gb" not in row
    assert asked == []


@pytest.mark.parametrize("system", ["Windows", "Linux"])
def test_an_ordinary_card_is_unchanged(monkeypatch, system):
    asked = _host(monkeypatch, _Discrete(), system = system, smi_total = 31.84, smi_used = 1.5)
    row = _usage()
    assert (row["vram_total_gb"], row["vram_used_gb"]) == (31.84, 1.5)
    assert "vram_free_gb" not in row and "vram_dedicated_gb" not in row
    assert hw.device_free_vram_gb(row) == pytest.approx(30.34)
    device = _inventory()
    assert device["memory_total_gb"] == 31.84
    assert not device.get("shared_memory") and "vram_dedicated_gb" not in device
    assert asked == []


def test_a_row_without_the_split_keeps_total_minus_used():
    assert hw.device_free_vram_gb({"vram_total_gb": 107.9, "vram_used_gb": 7.9}) == 100.0
    assert hw.device_free_vram_gb({"vram_total_gb": 8.0, "vram_used_gb": 9.0}) == 0.0
    assert hw.device_free_vram_gb({"vram_total_gb": 8.0, "vram_used_gb": None}) is None
    assert (
        hw.device_free_vram_gb({"vram_total_gb": 64.0, "vram_used_gb": 4.0, "vram_free_gb": 30.0})
        == 60.0
    )


def test_the_mcp_tools_read_the_same_free_memory():
    from studio_mcp.outputs import GpuDevice

    row = {"index": 0, "vram_total_gb": POOL_GB, "vram_used_gb": 1.0}
    assert GpuDevice(**row).free_gib() == pytest.approx(POOL_GB - 1.0)
    assert GpuDevice(**row, vram_free_gb = 46.0).free_gib() == 46.0
    assert GpuDevice(index = 0, vram_total_gb = 24.0).free_gib() is None
