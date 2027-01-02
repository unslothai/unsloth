# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import subprocess
import sys

import psutil
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import core.inference.api_monitor as api_monitor_module
import routes.system_live as system_live
from auth.authentication import get_current_subject
from core.inference.api_monitor import ApiMonitor
from routes.system_live import _Process, _Sample, build_reading
from utils.hardware import nvidia


def _sample(
    at,
    *,
    cores,
    disk = (0, 0),
    network = (0, 0),
    cpu_s = 0.0,
    child = None,
):
    processes = [_Process(pid = 1, name = "Unsloth Studio", cpu_s = cpu_s, rss_bytes = 100, threads = 12)]
    if child is not None:
        processes.append(child)
    return _Sample(
        at = at,
        cores = cores,
        disk = disk,
        network = network,
        processes = processes,
        started_at = 1_000.0,
    )


def test_first_reading_is_a_baseline_with_no_rates():
    reading = build_reading(_sample(10.0, cores = [(1.0, 2.0)]), None)
    assert reading["interval_s"] is None
    assert reading["cpu"]["per_core_percent"] is None
    assert reading["disk"] is None
    assert reading["network"] is None
    assert reading["process"]["cpu_percent"] is None
    assert reading["process"]["threads"] == 12
    assert reading["process"]["started_at"] == 1_000.0
    assert reading["process"]["processes"] == [
        {"pid": 1, "name": "Unsloth Studio", "cpu_percent": None, "rss_bytes": 100, "threads": 12}
    ]


def test_rates_are_deltas_over_the_window():
    before = _sample(
        10.0, cores = [(10.0, 100.0), (50.0, 100.0)], disk = (1_000, 2_000), network = (0, 0)
    )
    now = _sample(
        12.0,
        cores = [(60.0, 200.0), (50.0, 200.0)],
        disk = (5_000, 2_000),
        network = (4_000, 1_000),
        cpu_s = 1.0,
    )
    reading = build_reading(now, before)
    assert reading["interval_s"] == 2.0
    assert reading["cpu"]["per_core_percent"] == [50.0, 0.0]
    assert reading["disk"] == {"read_bytes_per_s": 2000.0, "write_bytes_per_s": 0.0}
    assert reading["network"] == {"recv_bytes_per_s": 2000.0, "sent_bytes_per_s": 500.0}
    assert reading["process"]["cpu_percent"] == 25.0


def test_processes_rate_per_pid_and_a_new_child_has_no_rate_yet():
    server = _Process(pid = 7, name = "llama-server", cpu_s = 10.0, rss_bytes = 5_000, threads = 4)
    before = _sample(1.0, cores = [(0.0, 1.0), (0.0, 1.0)], cpu_s = 1.0, child = server)
    busier = _Process(pid = 7, name = "llama-server", cpu_s = 12.0, rss_bytes = 6_000, threads = 4)
    reading = build_reading(
        _sample(2.0, cores = [(1.0, 2.0), (1.0, 2.0)], cpu_s = 1.0, child = busier), before
    )
    rows = reading["process"]["processes"]
    assert [(row["name"], row["cpu_percent"]) for row in rows] == [
        ("llama-server", 100.0),
        ("Unsloth Studio", 0.0),
    ]
    assert reading["process"]["threads"] == 16
    restarted = _Process(pid = 9, name = "llama-server", cpu_s = 0.5, rss_bytes = 6_000, threads = 4)
    reading = build_reading(
        _sample(2.0, cores = [(1.0, 2.0), (1.0, 2.0)], cpu_s = 1.0, child = restarted), before
    )
    assert [row["cpu_percent"] for row in reading["process"]["processes"]] == [None, 0.0]
    assert reading["process"]["cpu_percent"] == 0.0


def test_software_versions_are_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(system_live, "_software", None)
    monkeypatch.setattr(system_live, "_llama_cpp_version", lambda: calls.append(1) or "b9585")
    monkeypatch.setattr(nvidia, "driver_versions", lambda: ("595.112.07", "13.2"))
    first = system_live.software_versions()
    assert first["llama_cpp"] == "b9585"
    assert system_live.software_versions() is first
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("header", "driver", "cuda"),
    [
        ("Driver Version: 576.88   CUDA Version: 12.9", "576.88", "12.9"),
        ("KMD Version: 616.56        CUDA UMD Version: 13.4", "616.56", "13.4"),
        ("Driver Version: 610.47   CUDA UMD Version: 13.3", "610.47", "13.3"),
        ("no version here", None, None),
        (None, None, None),
    ],
)
def test_software_versions_read_every_driver_header(monkeypatch, header, driver, cuda):
    def run(argv, **_kwargs):
        if header is None:
            raise FileNotFoundError(argv[0])
        return subprocess.CompletedProcess(argv, 0, stdout = f"| NVIDIA-SMI 1.2   {header} |\n")

    monkeypatch.setattr(nvidia.gpu_query, "run_nvidia_smi", run)
    monkeypatch.setattr(system_live, "_software", None)
    monkeypatch.setattr(system_live, "_llama_cpp_version", lambda: None)
    monkeypatch.setattr(system_live.sys, "platform", "linux")
    nvidia.driver_versions.cache_clear()
    try:
        versions = system_live.software_versions()
    finally:
        nvidia.driver_versions.cache_clear()
    assert (versions["nvidia_driver"], versions["cuda"]) == (driver, cuda)


def test_a_counter_reset_reads_zero_not_negative():
    before = _sample(1.0, cores = [(5.0, 10.0)], disk = (9_000, 9_000))
    now = _sample(2.0, cores = [(6.0, 20.0)], disk = (10, 10))
    assert build_reading(now, before)["disk"] == {"read_bytes_per_s": 0.0, "write_bytes_per_s": 0.0}


def test_a_core_count_change_drops_per_core_figures():
    before = _sample(1.0, cores = [(1.0, 2.0)])
    now = _sample(2.0, cores = [(1.0, 2.0), (1.0, 2.0)])
    assert build_reading(now, before)["cpu"]["per_core_percent"] is None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(system_live, "_previous", None)
    monkeypatch.setattr(system_live, "_reading", None)
    app = FastAPI()
    app.include_router(system_live.router, prefix = "/api/system")
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    return TestClient(app)


def test_route_reads_real_counters_and_shares_one_window(client, monkeypatch):
    first = client.get("/api/system/live")
    assert first.status_code == 200
    assert first.json()["interval_s"] is None

    clock = {"now": system_live._previous.at + 1.0}
    monkeypatch.setattr(system_live.time, "monotonic", lambda: clock["now"])
    second = client.get("/api/system/live").json()
    assert second["interval_s"] == pytest.approx(1.0)
    assert second["software"]["python"]
    assert second["process"]["processes"][0]["rss_bytes"] > 0
    assert isinstance(second["cpu"]["per_core_percent"], list)
    assert all(0 <= value <= 100 for value in second["cpu"]["per_core_percent"])

    clock["now"] += 0.1
    assert client.get("/api/system/live").json() == second


def test_route_retakes_the_baseline_after_a_long_gap(client, monkeypatch):
    client.get("/api/system/live")
    clock = {"now": system_live._previous.at + system_live.MAX_WINDOW_S + 60.0}
    monkeypatch.setattr(system_live.time, "monotonic", lambda: clock["now"])
    stale = client.get("/api/system/live").json()
    assert stale["interval_s"] is None
    assert stale["disk"] is None and stale["cpu"]["per_core_percent"] is None

    clock["now"] += 1.0
    assert client.get("/api/system/live").json()["interval_s"] == pytest.approx(1.0)


@pytest.fixture
def grandchild():
    """This process with a child and a grandchild; yields both pids."""
    # The grandchild prints its own pid: macOS renames a Python process moments after it starts.
    code = (
        "import subprocess, sys; "
        "subprocess.call([sys.executable, '-c', 'import os; print(os.getpid(), flush = True); input()'])"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code], stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True
    )
    try:
        yield child.pid, int(child.stdout.readline())
    finally:
        child.communicate("\n\n", timeout = 30)


def _tree_rows():
    rows, started_at = system_live._read_processes(psutil)
    assert started_at == psutil.Process().create_time()
    return [(row.pid, row.name) for row in rows]


def test_process_rows_match_psutils_own_walk(monkeypatch, grandchild):
    rows = _tree_rows()
    monkeypatch.setattr(system_live, "linux_descendant_pids", lambda pid: None)
    walked = _tree_rows()
    assert rows[0] == walked[0] and rows[0][1] == "Unsloth Studio"
    assert set(rows) == set(walked) and len(rows) == len(walked)
    assert set(grandchild) <= {pid for pid, _ in rows}


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "the kernel lists children on Linux"
)
def test_a_tick_does_not_read_every_process_on_linux(monkeypatch, grandchild):
    def _scan(*args, **kwargs):
        raise AssertionError("read every process on the host")

    monkeypatch.setattr(psutil.Process, "children", _scan)
    assert set(grandchild) <= {pid for pid, _ in _tree_rows()}


def test_a_child_that_exits_during_the_walk_is_left_out(monkeypatch):
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    monkeypatch.setattr(system_live, "linux_descendant_pids", lambda pid: [gone.pid])
    assert [name for _, name in _tree_rows()] == ["Unsloth Studio"]


def test_route_requires_auth():
    app = FastAPI()
    app.include_router(system_live.router, prefix = "/api/system")
    assert TestClient(app).get("/api/system/live").status_code in (401, 403)


def test_running_stream_reports_a_live_rate_until_it_finishes(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(api_monitor_module.time, "monotonic", lambda: clock["now"])
    monitor = ApiMonitor()
    entry_id = monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "hi")

    monitor.append_reply(entry_id, "a")
    assert monitor.get(entry_id)["live_tok_per_sec"] is None
    for _ in range(20):
        clock["now"] += 0.05
        monitor.append_reply(entry_id, "b")
    assert monitor.get(entry_id)["live_tok_per_sec"] == pytest.approx(20.0)
    assert monitor.get(entry_id)["live_completion_tokens"] == 21

    monitor.append_reply(entry_id, "rest", stamp_first_token = False)
    assert monitor.get(entry_id)["live_tok_per_sec"] == pytest.approx(20.0)

    monitor.finish(entry_id)
    assert monitor.get(entry_id)["live_tok_per_sec"] is None
    assert monitor.get(entry_id)["live_completion_tokens"] is None


def test_engine_rate_replaces_the_delta_count_across_tool_rounds(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(api_monitor_module.time, "monotonic", lambda: clock["now"])
    monitor = ApiMonitor()
    entry_id = monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "hi")

    for step in range(10):
        monitor.append_reply(entry_id, "b")
        clock["now"] += 0.1
        monitor.set_perf(entry_id, tok_per_sec = 120.0, decode_ms = (step + 1) * 100.0)
    assert monitor.get(entry_id)["live_tok_per_sec"] == pytest.approx(120.0)

    clock["now"] += 5.0
    monitor.set_prompt_progress(entry_id, total = 500, processed = 100, cached = 0, time_ms = 50)
    monitor.set_perf(entry_id, tok_per_sec = 0.0, decode_ms = 0.0)
    assert monitor.get(entry_id)["live_tok_per_sec"] is None

    monitor.append_reply(entry_id, "c")
    clock["now"] += 0.1
    monitor.set_perf(entry_id, tok_per_sec = 900.0, decode_ms = 10.0)
    assert monitor.get(entry_id)["live_tok_per_sec"] is None
    monitor.set_perf(entry_id, tok_per_sec = 115.0, decode_ms = 400.0)
    assert monitor.get(entry_id)["live_tok_per_sec"] == pytest.approx(115.0)

    monitor.finish(entry_id)
    snapshot = monitor.get(entry_id)
    assert snapshot["live_tok_per_sec"] is None
    assert snapshot["tok_per_sec"] == pytest.approx(115.0)


def test_reasoning_deltas_count_toward_the_live_rate(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(api_monitor_module.time, "monotonic", lambda: clock["now"])
    monitor = ApiMonitor()
    entry_id = monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "hi")

    for _ in range(11):
        monitor.mark_first_token(entry_id)
        clock["now"] += 0.1
    snapshot = monitor.get(entry_id)
    assert snapshot["live_tok_per_sec"] == pytest.approx(10 / 1.1, abs = 0.01)
    assert snapshot["live_completion_tokens"] == 11

    for _ in range(10):
        monitor.append_reply(entry_id, "b")
        clock["now"] += 0.1
    assert monitor.get(entry_id)["live_completion_tokens"] == 21
    assert monitor.get(entry_id)["live_tok_per_sec"] == pytest.approx(20 / 2.1, abs = 0.01)

    monitor.mark_first_token(entry_id, decoded = False)
    assert monitor.get(entry_id)["live_completion_tokens"] == 21


def test_streamed_tool_call_deltas_count_toward_the_live_rate(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(api_monitor_module.time, "monotonic", lambda: clock["now"])
    monitor = ApiMonitor()
    entry_id = monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "hi")

    for position in range(11):
        monitor.accumulate_openai_tool_call(
            entry_id,
            choice_index = 0,
            tool_index = 0,
            call_id = "call_1" if position == 0 else None,
            name_fragment = "get_weather" if position == 0 else None,
            arguments_fragment = "{" if position == 0 else "x",
        )
        clock["now"] += 0.1
    snapshot = monitor.get(entry_id)
    assert snapshot["live_completion_tokens"] == 11
    assert snapshot["live_tok_per_sec"] == pytest.approx(10 / 1.1, abs = 0.01)


class _Nic:
    def __init__(self, received, sent):
        self.bytes_recv = received
        self.bytes_sent = sent


class _Nics:
    def __init__(self, nics):
        self._nics = nics

    def net_io_counters(self, pernic = False):
        return self._nics


def test_network_skips_loopback_but_not_a_nic_named_local_area_connection():
    nics = {
        "lo": _Nic(1_000, 1_000),
        "lo0": _Nic(1_000, 1_000),
        "Loopback Pseudo-Interface 1": _Nic(1_000, 1_000),
        "Local Area Connection": _Nic(5, 7),
        "Ethernet": _Nic(10, 20),
    }
    assert system_live._read_network(_Nics(nics)) == (15, 27)


class _Temp:
    def __init__(self, label, current):
        self.label = label
        self.current = current


class _Sensors:
    def __init__(self, chips):
        self._chips = chips

    def sensors_temperatures(self):
        return self._chips


def test_linux_cpu_temperature_prefers_the_package_sensor():
    read = system_live._linux_cpu_temperature
    intel = {"coretemp": [_Temp("Core 0", 70.0), _Temp("Package id 0", 64.0)]}
    assert read(_Sensors(intel)) == 64.0
    amd = {"nvme": [_Temp("Composite", 40.0)], "k10temp": [_Temp("Tctl", 55.5)]}
    assert read(_Sensors(amd)) == 55.5
    assert read(_Sensors({"cpu_thermal": [_Temp("", 48.0), _Temp("", 51.0)]})) == 51.0
    assert read(_Sensors({"nvme": [_Temp("Composite", 40.0)]})) is None
    assert read(object()) is None


def test_cpu_temperature_is_read_at_most_every_few_seconds(monkeypatch):
    # This fixture supplies only temperature. Keep it independent of the host's
    # active Windows reader. The V4 cache and its timing have dedicated tests.
    monkeypatch.setattr(system_live.sys, "platform", "linux")
    clock = {"now": 1000.0}
    reads = []
    monkeypatch.setattr(system_live.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(system_live, "_temperature", None)
    monkeypatch.setattr(
        system_live, "cpu_temperature_c", lambda: reads.append(1) or 40.0 + len(reads)
    )

    assert system_live._cached_cpu_temperature() == 41.0
    clock["now"] += 1.0
    assert system_live._cached_cpu_temperature() == 41.0
    clock["now"] += system_live.TEMPERATURE_TTL_S
    assert system_live._cached_cpu_temperature() == 42.0
    assert len(reads) == 2


def test_windows_temperature_and_power_share_a_fresh_snapshot(monkeypatch):
    stamp = [100.0]
    calls = []

    def sensor(with_age = False):
        calls.append(True)
        return (45, 80, round(stamp[0] * 1000) - 93500, 93500) if with_age else (45, 80)

    monkeypatch.setattr(system_live.sys, "platform", "win32")
    monkeypatch.setattr(system_live.time, "monotonic", lambda: stamp[0])
    monkeypatch.setattr(system_live.time, "time", lambda: stamp[0])
    monkeypatch.setattr(system_live, "_temperature", None)
    monkeypatch.setattr(system_live, "_lhm_sample", sensor)
    assert system_live._cached_cpu_temperature() == 45
    stamp[0] += 0.05
    assert system_live.cpu_telemetry()["sample_age_ms"] == 6550
    assert len(calls) == 1
    stamp[0] += 0.95
    assert system_live.cpu_telemetry()["sample_age_ms"] == 7500
    assert len(calls) == 2
    stamp[0] += 0.6
    monkeypatch.setattr(system_live, "_lhm_sample", lambda with_age = False: None)
    assert system_live._cached_cpu_temperature() is None
    assert system_live.cpu_telemetry()["power_draw_w"] is None


def test_live_poll_just_before_reader_update_cannot_pin_the_previous_sample(monkeypatch):
    # The reader needs slightly more than 2 s including the sensor read.
    clock = [100.0]
    calls = []

    def sensor(with_age = False):
        calls.append(True)
        stamp = 100000 if clock[0] < 102.021 else 102021
        return (45, 80 if stamp == 100000 else 110, round(clock[0] * 1000) - stamp, stamp)

    monkeypatch.setattr(system_live.sys, "platform", "win32")
    monkeypatch.setattr(system_live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(system_live.time, "time", lambda: clock[0])
    monkeypatch.setattr(system_live, "_temperature", None)
    monkeypatch.setattr(system_live, "_windows_snapshot", None)
    monkeypatch.setattr(system_live, "_lhm_sample", sensor)
    assert system_live.cpu_telemetry()["sampled_at_ms"] == 100000
    clock[0] = 101.0
    assert system_live._cached_cpu_temperature() == 45
    assert len(calls) == 1
    clock[0] = 102.002
    assert system_live._cached_cpu_temperature() == 45
    clock[0] = 103.0
    sample = system_live.cpu_telemetry()
    assert sample["sampled_at_ms"] == 102021
    assert sample["power_draw_w"] == 110
    assert sample["sample_age_ms"] == 979
    assert len(calls) == 3


def test_windows_reader_startup_is_not_cached_for_a_full_period(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(system_live.sys, "platform", "win32")
    monkeypatch.setattr(system_live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(system_live.time, "time", lambda: clock[0])
    monkeypatch.setattr(system_live, "_temperature", None)
    monkeypatch.setattr(system_live, "_windows_snapshot", None)
    monkeypatch.setattr(system_live, "_lhm_sample", lambda with_age: None)
    assert system_live.cpu_telemetry()["power_draw_w"] is None
    clock[0] += 0.6
    monkeypatch.setattr(system_live, "_lhm_sample", lambda with_age: (42, 75, 100, 100500))
    assert system_live.cpu_telemetry()["power_draw_w"] == 75


def test_package_history_keeps_unseen_publications_once_and_expires(monkeypatch):
    history = system_live._PackageHistory()
    clock = [100.0]
    monkeypatch.setattr(system_live.time, "time", lambda: clock[0])
    monkeypatch.setattr(system_live.time, "monotonic", lambda: clock[0])
    started = []
    monkeypatch.setattr(system_live.threading.Thread, "start", lambda self: started.append(self))
    assert history.snapshot(100000, 40) == [(100000, 40)]
    clock[0] = 102.0
    history.add(102000, 140)
    assert history.snapshot(100000, 40) == [(100000, 40)]
    history.add(102000, 140)
    assert history.snapshot(104000, 40) == [(100000, 40), (102000, 140), (104000, 40)]
    assert len(started) == 1
    assert history.snapshot(125000, 50) == [(125000, 50)]
    assert history.snapshot(99000, 50) == [(99000, 50)]
    clock[0] += 11
    history.run()
    assert not history.running and not history.samples


@pytest.mark.parametrize("version", [3, 4])
def test_windows_mapping_reads_exact_published_stamp_and_package_draw(monkeypatch, version):
    import struct

    clock = 1767225600
    stamp = clock * 1000 + (123 if version == 4 else 0)
    raw = (
        struct.pack("<qdd16xi4x", stamp, 45.34, 81.97, 1)
        if version == 4
        else struct.pack("<qdd8x", clock, 45.34, 81.97)
    )
    monkeypatch.setattr(system_live, "_read_cpu_map", lambda v, size: raw if v == version else None)
    monkeypatch.setattr(system_live.time, "time", lambda: clock + 1)
    assert system_live._lhm_sample(True) == (45.3, 82, clock * 1000 + 1000 - stamp, stamp)
    monkeypatch.setattr(system_live.time, "time", lambda: clock + 9)
    assert system_live._lhm_sample(True) is None


def test_cpu_reader_retries_one_interleaved_publication_without_reopening(monkeypatch):
    import ctypes
    import struct
    from types import SimpleNamespace

    clock = 1767225600
    payload = struct.pack("<qdd16xi4x", clock * 1000, 49, 139, 1)
    data = ctypes.create_string_buffer(struct.pack("<qdd16xi4x", (clock - 2) * 1000, 42, 45, 1))
    original_read = ctypes.string_at
    calls = []
    closed = []

    def read(addr, n):
        calls.append(n)
        if len(calls) == 2:
            data.raw = payload
        return original_read(addr, n)

    api = SimpleNamespace(
        OpenFileMappingW = lambda *_: 1,
        MapViewOfFile = lambda *_: ctypes.addressof(data),
        UnmapViewOfFile = lambda addr: closed.append("map"),
        CloseHandle = lambda handle: closed.append("handle"),
    )
    monkeypatch.setattr(system_live, "_mapping_api", lambda: api)
    monkeypatch.setattr(ctypes, "string_at", read)
    monkeypatch.setattr(system_live.time, "time", lambda: clock + 0.25)
    assert system_live._lhm_sample(True) == (49, 139, 250, clock * 1000)
    assert closed == ["map", "handle"] and len(calls) <= 6


def test_nonfinite_package_temperature_falls_back_to_valid_core():
    intel = {"coretemp": [_Temp("Package id 0", float("inf")), _Temp("Core 0", 43.0)]}
    assert system_live._linux_cpu_temperature(_Sensors(intel)) == 43.0
