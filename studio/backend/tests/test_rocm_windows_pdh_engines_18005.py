# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#18005: one adapter's engine utilization from an in-process PDH query, with a stand-in pdh.dll."""

import ctypes
from ctypes import wintypes

import pytest

from utils.hardware import hardware as hw

_LUID = 0x15369
_MORE_DATA = 0x800007D2


class _Value(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _Item(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _Value)]


class _FakePdh:
    def __init__(self):
        self.samples = [
            ("pid_1_luid_0x00000000_0x00015369_phys_0_eng_2_engtype_compute 0", 0, 96.5)
        ]
        self.paths, self.collects, self.closed = [], 0, []
        self.fail_collect = False
        self.sizing_status = _MORE_DATA
        self.read_status = 0
        self._names = []

    def PdhOpenQueryW(self, source, user, ref):
        ref._obj.value = 11
        return 0

    def PdhAddEnglishCounterW(self, query, path, user, ref):
        self.paths.append(path)
        ref._obj.value = 22
        return 0

    def PdhCollectQueryData(self, query):
        self.collects += 1
        return 0xC0000BBA if self.fail_collect else 0

    def PdhCloseQuery(self, query):
        self.closed.append(query.value if hasattr(query, "value") else query)
        return 0

    def PdhGetFormattedCounterArrayW(self, counter, fmt, size, count, buf):
        need = ctypes.sizeof(_Item) * len(self.samples)
        if buf is None:
            size._obj.value, count._obj.value = need, len(self.samples)
            return self.sizing_status
        if self.read_status:
            return self.read_status
        self._names = [ctypes.create_unicode_buffer(n) for n, _, _ in self.samples]
        items = (_Item * len(self.samples))()
        for i, ((_, status, value), name) in enumerate(zip(self.samples, self._names)):
            items[i].szName = ctypes.cast(name, wintypes.LPWSTR)
            items[i].FmtValue.CStatus = status
            items[i].FmtValue.doubleValue = value
        ctypes.memmove(buf, items, need)
        count._obj.value = len(self.samples)
        return 0


class _Clock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += s


@pytest.fixture
def pdh(monkeypatch):
    fake = _FakePdh()
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "_rocm_windows_pdh", lambda: fake)
    monkeypatch.setattr(hw, "_rocm_win_pdh_queries", {})
    monkeypatch.setattr(hw, "time", _Clock())
    monkeypatch.setattr(
        hw.subprocess, "run", lambda *a, **k: pytest.fail("the per-adapter read must spawn nothing")
    )
    return fake


def test_reads_the_adapters_busiest_engine_in_process(pdh):
    assert hw._rocm_windows_perf_counter_gpu_util_pct(_LUID) == 96.5
    assert pdh.paths == ["\\GPU Engine(*luid_0x00000000_0x00015369*)\\Utilization Percentage"]


def test_one_query_per_adapter_and_a_rate_needs_an_interval(pdh):
    hw._rocm_windows_perf_counter_gpu_util_pct(_LUID)
    first = pdh.collects
    hw._rocm_windows_perf_counter_gpu_util_pct(_LUID)
    assert pdh.collects == first
    hw.time.now += hw._ROCM_WIN_PDH_MIN_INTERVAL_S
    pdh.samples = [("pid_1_luid_0x00000000_0x00015369_phys_0_eng_2_engtype_compute 0", 0, 40.0)]
    assert hw._rocm_windows_perf_counter_gpu_util_pct(_LUID) == 40.0
    assert pdh.collects == first + 1
    assert len(pdh.paths) == 1


def test_invalid_instances_and_other_adapters_are_not_readings(pdh):
    pdh.samples = [
        ("pid_1_luid_0x00000000_0x00015369_phys_0_eng_2_engtype_compute 0", 0xC0000BC6, 99.0),
        ("pid_2_luid_0x00000000_0x00153690_phys_0_eng_2_engtype_compute 0", 0, 88.0),
        ("pid_3_luid_0x00000000_0x00015369_phys_0_eng_0_engtype_3d", 1, 3.0),
    ]
    assert hw._rocm_windows_perf_counter_gpu_util_pct(_LUID) == 3.0


def test_a_failed_collect_drops_the_query_and_reopens_next_poll(pdh):
    hw._rocm_windows_perf_counter_gpu_util_pct(_LUID)
    pdh.fail_collect = True
    hw.time.now += 5
    assert hw._rocm_windows_perf_counter_gpu_util_pct(_LUID) is None
    assert hw._rocm_win_pdh_queries == {}
    assert pdh.closed
    pdh.fail_collect = False
    hw.time.now += 5
    assert hw._rocm_windows_perf_counter_gpu_util_pct(_LUID) == 96.5
    assert len(pdh.paths) == 2


@pytest.mark.parametrize("stage", ["sizing_status", "read_status"])
def test_npu_format_failure_falls_back_and_reopens_the_query(pdh, monkeypatch, stage):
    calls = []

    def powershell(ps):
        calls.append(ps)
        return f"{pdh.samples[0][0]}|42.5"

    monkeypatch.setattr(hw, "_rocm_windows_counter_stdout_uncached", powershell)
    with monkeypatch.context() as patch:
        patch.setattr(pdh, stage, 0xC0000BC6)  # PDH_INVALID_DATA
        assert hw._npu_engine_load(_LUID) == 42.5
    assert pdh.closed == [11]
    assert _LUID not in hw._rocm_win_pdh_queries
    assert hw._npu_engine_load(_LUID) == 96.5
    assert len(pdh.paths) == 2
    assert len(calls) == 1 and "Get-Counter" in calls[0]


@pytest.mark.parametrize(
    "stage, status",
    [
        ("sizing_status", 0),
        ("sizing_status", 0x800007D5),
        ("read_status", 0x800007D5),
    ],  # PDH_NO_DATA
)
def test_npu_no_data_keeps_the_query_without_powershell(pdh, monkeypatch, stage, status):
    monkeypatch.setattr(hw, "_npu_powershell_samples", lambda _: pytest.fail("unexpected fallback"))
    with monkeypatch.context() as patch:
        if status == 0:
            patch.setattr(pdh, "samples", [])
        patch.setattr(pdh, stage, status)
        assert hw._npu_engine_load(_LUID) is None
    assert not pdh.closed
    hw.time.now += hw._ROCM_WIN_PDH_MIN_INTERVAL_S
    assert hw._npu_engine_load(_LUID) == 96.5
    assert len(pdh.paths) == 1


def test_no_pdh_is_unknown_not_a_crash(monkeypatch):
    monkeypatch.setattr(hw.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hw, "_rocm_win_pdh_queries", {})

    def missing():
        raise OSError("pdh.dll")

    monkeypatch.setattr(hw, "_rocm_windows_pdh", missing)
    assert hw._rocm_windows_perf_counter_gpu_util_pct(_LUID) is None


def test_a_query_for_a_luid_no_device_has_is_closed(monkeypatch):
    """A driver restart moves the LUID; the old query is never collected again, so it must be closed."""
    fake = _FakePdh()
    monkeypatch.setattr(hw, "_rocm_windows_pdh", lambda: fake)
    monkeypatch.setattr(
        hw,
        "_rocm_win_pdh_queries",
        {
            _LUID: [wintypes.HANDLE(11), wintypes.HANDLE(22), 0.0, []],
            0x777: [wintypes.HANDLE(33), wintypes.HANDLE(44), 0.0, []],
        },
    )
    hw._rocm_windows_pdh_prune({0x777})
    assert list(hw._rocm_win_pdh_queries) == [0x777] and fake.closed == [11]
