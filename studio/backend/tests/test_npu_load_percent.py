# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import time

import pytest

from utils.hardware import hardware as hw

# 0x1a5c9, as Get-PnpDeviceProperty returns DEVPKEY_GPU_LUID.
_NPU_LUID = 107977
_LUID_AT_START = hw._npu_luid_at
_COUNTERS = (
    # Processes on one engine add up; the busiest engine wins.
    "pid_10_luid_0x00000000_0x0001a5c9_phys_0_eng_0_engtype_Compute|30\n"
    "pid_11_luid_0x00000000_0x0001a5c9_phys_0_eng_0_engtype_Compute|12.5\n"
    "pid_11_luid_0x00000000_0x0001a5c9_phys_0_eng_1_engtype_Compute|20\n"
    # A GPU's engine, matched by a looser filter, is not the NPU.
    "pid_12_luid_0x00000000_0x00017778_phys_0_eng_0_engtype_3D|99\n"
)


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def host(monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "_npu_load_cache", None, raising = False)
    monkeypatch.setattr(hw, "_npu_luid", None, raising = False)
    monkeypatch.setattr(hw, "_npu_luid_at", _LUID_AT_START)
    monkeypatch.setattr(hw, "_npu_hardware", {"present": True, "supported": True}, raising = False)
    clock = _Clock()
    monkeypatch.setattr(hw, "time", clock)
    state = {"luid": f"{_NPU_LUID}\n", "counters": _COUNTERS, "calls": []}

    def run(ps):
        state["calls"].append(ps)
        clock.now += 1.0
        if "Get-PnpDeviceProperty" in ps:
            return state["luid"]
        if "GPU Engine" in ps:
            return state["counters"]
        raise AssertionError(ps)

    monkeypatch.setattr(hw, "_rocm_windows_counter_stdout_uncached", run)
    monkeypatch.setattr(hw, "_rocm_windows_adapter_engine_samples", lambda luid: None)
    state["clock"] = clock
    return state


def test_npu_load_is_its_busiest_engine_summed_over_processes(host):
    assert hw.npu_load_percent() == 42.5
    probe, sample = host["calls"]
    assert "DEV_17F0" in probe
    assert "luid_0x00000000_0x0001a5c9" in sample.lower()


def test_no_supported_npu_never_spawns_a_probe(host, monkeypatch):
    monkeypatch.setattr(hw, "_npu_hardware", {"present": True, "supported": False})
    assert hw.npu_load_percent() is None
    assert host["calls"] == []


def test_off_windows_there_is_no_load_source(host, monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Linux")
    assert hw.npu_load_percent() is None
    assert host["calls"] == []


def test_an_adapter_missing_from_the_counters_is_unknown_not_idle(host):
    host["counters"] = "pid_12_luid_0x00000000_0x00017778_phys_0_eng_0_engtype_3D|99\n"
    assert hw.npu_load_percent() is None


def test_no_luid_for_the_npu_is_unknown(host):
    host["luid"] = None
    assert hw.npu_load_percent() is None
    assert all("GPU Engine" not in ps for ps in host["calls"])


def test_a_missing_luid_is_looked_up_once_a_minute(host):
    host["luid"] = None
    for _ in range(5):
        assert hw.npu_load_percent() is None
        host["clock"].now += 10.0
    assert sum("Get-PnpDeviceProperty" in ps for ps in host["calls"]) == 1
    host["clock"].now += 60.0
    hw.npu_load_percent()
    assert sum("Get-PnpDeviceProperty" in ps for ps in host["calls"]) == 2


def test_the_first_sample_looks_up_the_luid_even_right_after_boot(host):
    host["clock"].now = 5.0
    assert hw.npu_load_percent() == 42.5
    assert sum("Get-PnpDeviceProperty" in ps for ps in host["calls"]) == 1


@pytest.mark.parametrize("uptime", [5.0, 1000.0], ids = ["just-booted", "past-lookup-interval"])
def test_qualcomm_uses_its_device_node_on_the_first_sample(host, monkeypatch, uptime):
    from utils import qualcomm_npu

    node = r"ACPI\QCOM0D0A\0"
    host["clock"].now = uptime
    monkeypatch.setitem(hw._npu_hardware, "vendor", "qualcomm")
    monkeypatch.setitem(hw._npu_hardware, "device_node", node)
    probes = []

    def adapter_luid(instance):
        probes.append(instance)
        return _NPU_LUID

    monkeypatch.setattr(qualcomm_npu, "adapter_luid", adapter_luid)
    assert hw.npu_load_percent() == 42.5
    assert probes == [node]
    assert all("Get-PnpDeviceProperty" not in ps for ps in host["calls"])


def test_a_missing_qualcomm_device_node_does_not_select_an_amd_adapter(host, monkeypatch):
    monkeypatch.setitem(hw._npu_hardware, "vendor", "qualcomm")
    assert hw.npu_load_percent() is None
    assert host["calls"] == []


def test_an_idle_npu_reads_zero(host):
    host["counters"] = "pid_10_luid_0x00000000_0x0001a5c9_phys_0_eng_0_engtype_Compute|0\n"
    assert hw.npu_load_percent() == 0.0


def test_an_infinite_sample_is_not_a_full_load(host):
    host["counters"] = (
        "pid_10_luid_0x00000000_0x0001a5c9_phys_0_eng_0_engtype_Compute|Infinity\n"
        "pid_10_luid_0x00000000_0x0001a5c9_phys_0_eng_1_engtype_Compute|7\n"
    )
    assert hw.npu_load_percent() == 7.0


def test_polls_inside_the_window_share_one_sample(host):
    assert hw.npu_load_percent() == 42.5
    spawned = len(host["calls"])
    host["clock"].now += 1.0
    assert hw.npu_load_percent() == 42.5
    assert len(host["calls"]) == spawned
    host["clock"].now += 30.0
    hw.npu_load_percent()
    assert len(host["calls"]) == spawned + 1


def test_an_idle_npu_missing_from_the_counters_keeps_its_luid(host):
    # With no model loaded, Windows lists no NPU engine instances.
    host["counters"] = "__NONE__\n"
    assert hw.npu_load_percent() is None
    host["clock"].now += 30.0
    assert hw.npu_load_percent() is None
    assert sum("Get-PnpDeviceProperty" in ps for ps in host["calls"]) == 1
    # A driver restart can give the NPU a new LUID.
    host["clock"].now += 60.0
    hw.npu_load_percent()
    host["clock"].now += 30.0
    hw.npu_load_percent()
    assert sum("Get-PnpDeviceProperty" in ps for ps in host["calls"]) == 2


def test_a_luid_that_left_the_counters_is_looked_up_again(host):
    host["clock"].now = 0.0
    assert hw.npu_load_percent() == 42.5
    host["counters"] = None
    host["clock"].now += 10.0
    assert hw.npu_load_percent() is None
    host["counters"] = _COUNTERS
    host["clock"].now += 10.0
    assert hw.npu_load_percent() == 42.5
    assert sum("Get-PnpDeviceProperty" in ps for ps in host["calls"]) == 2


def test_system_route_reports_the_npu_load(monkeypatch):
    import main
    import utils.hardware

    monkeypatch.setattr(
        main,
        "_get_cached_system_gpu_info",
        lambda logger, **kwargs: ({"available": False}, {"available": False}),
    )
    monkeypatch.setattr(utils.hardware, "npu_load_percent", lambda: 17.5)
    assert main.get_system_info(current_subject = "test")["npu_load_percent"] == 17.5


def test_windows_npu_samples_the_adapter_in_process(host, monkeypatch):
    rows = [(line.split("|")[0], float(line.split("|")[1])) for line in _COUNTERS.splitlines()]
    seen = []

    def samples(luid):
        seen.append(luid)
        return rows

    monkeypatch.setattr(hw, "_rocm_windows_adapter_engine_samples", samples)
    assert hw.npu_load_percent() == 42.5
    assert seen == [_NPU_LUID]
    assert len(host["calls"]) == 1 and "Get-PnpDeviceProperty" in host["calls"][0]
    host["clock"].now += 30.0
    rows.clear()
    assert hw.npu_load_percent() is None
    assert len(host["calls"]) == 1


def test_gpu_inventory_does_not_discard_an_active_npu_query(host, monkeypatch):
    entry = [object(), object(), 0.0, None]
    monkeypatch.setattr(hw, "_npu_luid", _NPU_LUID)
    monkeypatch.setattr(hw, "_rocm_win_pdh_queries", {_NPU_LUID: entry})
    hw._rocm_windows_pdh_prune({1234})
    assert hw._rocm_win_pdh_queries[_NPU_LUID] is entry
