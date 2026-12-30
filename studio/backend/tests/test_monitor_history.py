# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sqlite3
import threading

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import core.inference.api_monitor as api_monitor_module
from auth.authentication import get_current_subject
from core import monitor_history
from core.inference.api_monitor import ApiMonitor
from routes import monitor_history as history_route
from storage import monitor_history_db as store, studio_db
from storage.monitor_history_db import GpuReading, Reading
from utils.account_context import AccountContext, bind_account

NOW = 1_800_000_000

SYSTEM = {
    "ram_used_gb": 12.5,
    "gpu": {
        "available": True,
        "backend": "cuda",
        "devices": [
            {
                "index": 0,
                "index_kind": "physical",
                "name": "NVIDIA RTX 4090",
                "gpu_utilization_pct": 40,
                "vram_used_gb": 8.0,
                "temperature_c": 55,
                "power_draw_w": None,
            }
        ],
    },
    "inference_gpu": {"available": True, "backend": "cuda", "devices": [{"index": 0}]},
}


@pytest.fixture(autouse = True)
def studio_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    yield tmp_path
    monitor_history.shutdown()


def _threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name == "monitor-history"]


def test_nothing_records_until_the_owner_opts_in(studio_home):
    monitor_history.start(lambda: SYSTEM)
    assert monitor_history.status()["enabled"] is False
    assert _threads() == []
    assert not store.history_path().exists()


def test_opting_in_records_and_opting_out_stops_but_keeps_the_history():
    taken = threading.Event()

    def read():
        taken.set()
        return SYSTEM

    monitor_history.start(read)
    monitor_history.set_history_enabled(True)
    assert _threads() == ["monitor-history"]
    assert taken.wait(10)
    monitor_history.set_history_enabled(False)
    assert _threads() == []
    samples = monitor_history.load_history(3600, 400)["samples"]
    assert samples[-1]["ram"] == 12.5
    assert samples[-1]["gpus"][0]["key"] == "gpu:physical:0:NVIDIA RTX 4090"
    assert samples[-1]["gpus"][0]["power"] is None


def test_the_choice_survives_a_restart():
    monitor_history.start(lambda: SYSTEM)
    monitor_history.set_history_enabled(True)
    monitor_history.shutdown()
    assert _threads() == []
    monitor_history.start(lambda: SYSTEM)
    assert _threads() == ["monitor-history"]


def test_a_card_only_llama_cpp_uses_is_recorded_beside_the_training_card():
    vulkan = {"index": 1, "index_kind": "vulkan", "name": "Radeon", "vram_used_gb": 2}
    found = monitor_history.gpu_readings(
        SYSTEM["gpu"], {"available": True, "backend": "vulkan", "devices": [vulkan]}
    )
    assert [gpu.key for gpu in found] == [
        "gpu:physical:0:NVIDIA RTX 4090",
        "inference:vulkan:1:Radeon",
    ]
    assert monitor_history.gpu_readings(None, {"available": False, "devices": [vulkan]}) == []


def _minute(start: int, cpus: list[float], **extra) -> list[Reading]:
    return [Reading(t = start + 10 * i, cpu = cpu, **extra) for i, cpu in enumerate(cpus)]


def test_minutes_keep_the_average_and_the_peak_after_the_detail_expires():
    start = NOW // 60 * 60
    gpus = (GpuReading("gpu:physical:0:A", load = 10, temp = 40),)
    hot = (GpuReading("gpu:physical:0:A", load = 100, temp = 80),)
    readings = _minute(start, [10, 10, 10, 10, 10], gpus = gpus, decode = 0.0)
    store.save([*readings, Reading(t = start + 50, cpu = 70, gpus = hot, decode = 90.0)], now = start + 60)
    later = start + 2 * 24 * 3600
    store.save([Reading(t = later, cpu = 5)], now = later)

    assert [s["cpu"] for s in store.load(3600, 400, now = later)["samples"]] == [5]
    week = store.load(7 * 24 * 3600, 1000, now = later)["samples"]
    assert week[0]["cpu"] == 20 and week[0]["peak"]["cpu"] == 70
    assert week[0]["decode"] == 90
    gpu = week[0]["gpus"][0]
    assert (gpu["load"], gpu["peak"]["load"], gpu["temp"], gpu["peak"]["temp"]) == (
        25,
        100,
        46.7,
        80,
    )


@pytest.mark.parametrize("partial", [False, True])
def test_old_history_keeps_rows_and_does_not_invent_package_power(partial):
    path = store.history_path()
    path.parent.mkdir(parents = True, exist_ok = True)
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "CREATE TABLE readings (step INTEGER, t INTEGER, cpu REAL, cpu_temp REAL, ram REAL, "
            "decode REAL, disk_read REAL, disk_write REAL, net_recv REAL, net_sent REAL, "
            "cpu_peak REAL, ram_peak REAL, PRIMARY KEY(step,t)) WITHOUT ROWID"
        )
        conn.execute("INSERT INTO readings(step,t,cpu) VALUES (10,?,17)", (NOW - 60,))
        if partial:
            conn.execute("ALTER TABLE readings ADD COLUMN cpu_power REAL")
        conn.commit()
    finally:
        conn.close()
    prior = store.load(3600, 400, now = NOW)["samples"][0]
    assert prior["cpu"] == 17 and prior["cpu_power"] is None
    assert prior["peak"]["cpu_power"] is None
    store.save(
        [
            Reading(t = NOW, cpu_power = 0),
            Reading(t = NOW + 10, cpu_power = 100),
            Reading(t = NOW + 20, cpu_power = None),
        ],
        now = NOW + 60,
    )
    detail = store.load(3600, 400, now = NOW + 60)["samples"]
    assert [r["cpu_power"] for r in detail] == [None, 0, 100, None]
    later = NOW + 2 * 24 * 3600
    store.save([Reading(t = later, cpu = 7)], now = later)
    summary = store.load(7 * 24 * 3600, 1000, now = later)["samples"]
    measured = [r for r in summary if r["cpu_power"] is not None]
    assert len(measured) == 1
    assert measured[0]["cpu_power"] == 50 and measured[0]["peak"]["cpu_power"] == 100


def test_history_reads_one_package_sample_without_starting_the_meter(monkeypatch):
    from routes import system_live

    calls = []

    def sensor():
        calls.append(True)
        return {"temperature_c": 61.0, "power_draw_w": 83.5}

    monkeypatch.setattr(system_live, "cpu_telemetry", sensor)
    reading = monitor_history.MonitorHistoryRecorder(lambda: SYSTEM)._read()
    assert len(calls) == 1
    assert (reading.cpu_temp, reading.cpu_power) == (61.0, 83.5)


def test_failed_history_start_leaves_no_unjoinable_thread(monkeypatch):
    monitor_history.set_history_enabled(True)

    def fail(self):
        raise RuntimeError("no worker")

    monkeypatch.setattr(monitor_history.MonitorHistoryRecorder, "start", fail)
    with pytest.raises(RuntimeError, match = "no worker"):
        monitor_history.start(lambda: SYSTEM)
    assert monitor_history._recorder is None
    monitor_history.shutdown()


def test_history_retries_a_failed_batch_and_respects_clear_while_reading(monkeypatch):
    recorder = monitor_history.MonitorHistoryRecorder(lambda: SYSTEM)
    pending = iter(range(NOW, NOW + 100, 10))
    monkeypatch.setattr(recorder, "_read", lambda: Reading(t = next(pending), cpu_power = 45))
    with monkeypatch.context() as m:

        def fail(*args, **kwargs):
            raise sqlite3.OperationalError("locked")

        m.setattr(store, "save", fail)
        for _ in range(6):
            recorder.take()
    recorder.take()
    recorder.flush()
    assert len(store.load(3600, 400, now = NOW + 100)["samples"]) == 7

    def before_clear():
        recorder.clear()
        return Reading(t = NOW + 70, cpu_power = 175)

    monkeypatch.setattr(recorder, "_read", before_clear)
    recorder.take()
    recorder.flush()
    assert not store.load(3600, 400, now = NOW + 100)["samples"]


def test_retry_limit_and_failed_history_clear_preserve_recent_samples(monkeypatch):
    recorder = monitor_history.MonitorHistoryRecorder(lambda: SYSTEM)
    times = iter(range(NOW, NOW + 660, 10))
    monkeypatch.setattr(recorder, "_read", lambda: Reading(t = next(times), cpu_power = 55))

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("locked")

    with monkeypatch.context() as m:
        m.setattr(store, "save", fail)
        m.setattr(store, "clear", fail)
        for _ in range(66):
            recorder.take()
        with pytest.raises(sqlite3.OperationalError):
            recorder.clear()
    recorder.flush()
    samples = store.load(3600, 400, now = NOW + 660)["samples"]
    assert len(samples) == 60
    assert samples[0]["t"] == NOW + 60
    assert samples[-1]["t"] == NOW + 650


def test_a_minute_split_across_two_writes_is_counted_whole():
    start = NOW // 60 * 60
    store.save(_minute(start, [0, 0, 0]), now = start + 29)
    store.save([Reading(t = start + 30, cpu = 90)], now = start + 61)
    store.save([Reading(t = start + 70, cpu = 1)], now = start + 71)
    minute = store.load(7 * 24 * 3600, 1000, now = start + 71)["samples"][0]
    assert minute["cpu"] == 22.5


def test_old_history_is_deleted_on_its_own():
    old = NOW - store.SUMMARY_KEEP_S - 3600
    store.save([Reading(t = old, cpu = 1)], now = old + 60)
    assert store.usage()["oldest_at"] is not None
    store.save([Reading(t = NOW, cpu = 2)], now = NOW)
    assert store.usage()["oldest_at"] == NOW


def test_a_clock_set_ahead_by_mistake_deletes_nothing(monkeypatch):
    wall, ticks = [float(NOW)], [0.0]
    monkeypatch.setattr(monitor_history.time, "time", lambda: wall[0])
    monkeypatch.setattr(monitor_history.time, "monotonic", lambda: ticks[0])
    recorder = monitor_history.MonitorHistoryRecorder(lambda: SYSTEM)

    def pass_time(seconds, jump = 0):
        ticks[0] += seconds
        wall[0] += seconds + jump
        recorder._pending = [Reading(t = int(wall[0]), cpu = 1.0)]
        recorder.flush()

    def oldest():
        return store.usage()["oldest_at"]

    pass_time(0)
    pass_time(700)
    pass_time(60, jump = 90 * 86400)
    pass_time(60)
    assert oldest() <= NOW
    pass_time(600)
    assert oldest() > NOW + 80 * 86400


def test_a_full_disk_is_reported_once_until_it_clears(monkeypatch):
    told = []
    monkeypatch.setattr(monitor_history.logger, "warning", lambda *args: told.append(args))
    working = store.save
    recorder = monitor_history.MonitorHistoryRecorder(lambda: SYSTEM)

    def flush(broken):
        def save(*args, **kwargs):
            if broken:
                raise sqlite3.OperationalError("database or disk is full")
            working(*args, **kwargs)

        monkeypatch.setattr(store, "save", save)
        recorder._pending = [Reading(t = NOW)]
        recorder.flush()

    for broken in (True, True, False, True):
        flush(broken)
    assert len(told) == 2


def test_a_day_is_thinned_to_what_a_chart_can_show():
    start = NOW - 24 * 3600
    store.save([Reading(t = start + 10 * i, cpu = i % 100) for i in range(8640)], now = NOW)
    day = store.load(24 * 3600, 400, now = NOW)
    assert day["bucket_s"] == 220
    assert 390 <= len(day["samples"]) <= 401
    assert day["samples"][5]["peak"]["cpu"] > day["samples"][5]["cpu"]


def test_clear_empties_the_history_and_gives_the_space_back():
    store.save(_minute(NOW, [1.0] * 6000), now = NOW + 60_000)
    size = store.history_path().stat().st_size
    monitor_history.clear_history()
    assert store.usage() == {"size_bytes": 0, "oldest_at": None}
    assert store.history_path().stat().st_size < size / 4


def test_rates_do_not_average_a_sleeping_machine(monkeypatch):
    clock = [float(NOW)]
    monkeypatch.setattr(monitor_history.time, "time", lambda: clock[0])
    recorder = monitor_history.MonitorHistoryRecorder(lambda: SYSTEM)
    assert recorder._read().disk_read is None
    clock[0] += 3600
    assert recorder._read().cpu is None


@pytest.mark.parametrize("phase", [0.0, 0.05, 4.9, 5.1, 9.95, 9.9999])
def test_readings_never_sit_a_sliver_apart(monkeypatch, phase):
    recorder = monitor_history.MonitorHistoryRecorder(lambda: SYSTEM)
    monkeypatch.setattr(monitor_history.time, "time", lambda: NOW + phase)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        recorder._stop.set()

    monkeypatch.setattr(recorder, "take", lambda: None)
    monkeypatch.setattr(recorder._stop, "wait", wait)
    recorder._run()
    assert 5 <= waits[0] <= 15
    assert (NOW + phase + waits[0]) % 10 == pytest.approx(0, abs = 1e-3)


def test_recording_asks_for_the_hardware_once_and_reads_it_when_known(monkeypatch):
    import main

    asked, probed = [], []
    monkeypatch.setattr(main, "start_background_detection", lambda: asked.append(1))
    monkeypatch.setattr(
        main, "_get_cached_system_gpu_info", lambda *a, **k: probed.append(1) or ({}, {})
    )
    detected = threading.Event()
    monkeypatch.setattr(main._hw_module, "DETECTION_COMPLETE", detected)
    reading = main._monitor_history_system()
    assert reading["ram_used_gb"] > 0 and reading["gpu"] is None
    assert (asked, probed) == ([1], [])
    detected.set()
    main._monitor_history_system()
    assert (asked, probed) == ([1], [1])


def test_the_last_of_two_overlapping_servers_stops_the_recorder():
    monitor_history.set_history_enabled(True)
    monitor_history.start(lambda: SYSTEM)
    monitor_history.start(lambda: SYSTEM)
    monitor_history.shutdown()
    assert _threads() == ["monitor-history"]
    monitor_history.shutdown()
    assert _threads() == []


def _finished(monitor: ApiMonitor, clock: list[float], *, tokens: int, seconds: float) -> None:
    entry = monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "")
    clock[0] += seconds
    monitor.set_perf(entry, decode_ms = seconds * 1000, tok_per_sec = tokens / seconds)
    monitor.finish(entry)


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(api_monitor_module.time, "monotonic", lambda: now[0])
    return now


def test_replies_one_after_another_do_not_add_up(clock):
    monitor = ApiMonitor()
    for _ in range(4):
        _finished(monitor, clock, tokens = 100, seconds = 2)
    clock[0] += 1
    assert monitor.generation_speed(10) == 50


def test_replies_side_by_side_add_up(clock):
    monitor = ApiMonitor()
    ids = [
        monitor.start(endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "")
        for _ in range(3)
    ]
    clock[0] += 4
    for entry in ids:
        monitor.set_perf(entry, decode_ms = 4000, tok_per_sec = 20)
        monitor.finish(entry)
    assert monitor.generation_speed(10) == 60


def test_idle_reads_zero_and_a_disabled_monitor_reads_unknown(clock):
    monitor = ApiMonitor()
    _finished(monitor, clock, tokens = 100, seconds = 2)
    clock[0] += 60
    assert monitor.generation_speed(10) == 0
    assert ApiMonitor(enabled = False).generation_speed(10) is None


def _client(account: AccountContext | None = None) -> TestClient:
    async def subject():
        if account is not None:
            bind_account(account)
        return "someone"

    app = FastAPI()
    app.include_router(history_route.router, prefix = "/api/system/history")
    app.dependency_overrides[get_current_subject] = subject
    return TestClient(app)


def test_the_owner_turns_it_on_reads_it_and_clears_it():
    monitor_history.start(lambda: SYSTEM)
    client = _client()
    assert client.get("/api/system/history/settings").json()["enabled"] is False
    assert client.put("/api/system/history/settings", json = {"enabled": "yes"}).status_code == 422
    turned_on = client.put("/api/system/history/settings", json = {"enabled": True}).json()
    assert turned_on["enabled"] and turned_on["recording"] and turned_on["keep_days"] == 30
    assert client.get("/api/system/history?window_s=3600").json()["bucket_s"] == 10
    client.put("/api/system/history/settings", json = {"enabled": False})
    assert client.delete("/api/system/history").json()["oldest_at"] is None
    assert client.get("/api/system/history").json()["samples"] == []


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/settings"), ("put", "/settings"), ("get", ""), ("delete", "")],
)
def test_other_accounts_cannot_see_or_change_it(method, path):
    client = _client(AccountContext("bob-id", "bob"))
    body = {"json": {"enabled": True}} if method == "put" else {}
    assert getattr(client, method)(f"/api/system/history{path}", **body).status_code == 403
    assert monitor_history.history_enabled() is False


def test_a_file_nothing_can_be_read_from_is_replaced(studio_home):
    path = store.history_path()
    path.write_bytes(b"not a database" * 500)
    monitor_history.start(lambda: SYSTEM)
    assert monitor_history.status()["oldest_at"] is None
    assert monitor_history.set_history_enabled(True)
    store.save([Reading(t = NOW, cpu = 5)], now = NOW)
    assert store.load(3600, 400, now = NOW)["samples"][0]["cpu"] == 5
    monitor_history.clear_history()
    assert [p.name for p in studio_home.glob("monitor_history.db.damaged*")] == []


def _damage_a_page() -> None:
    store.save([Reading(t = NOW + 10 * i, cpu = i % 100) for i in range(8000)], now = NOW + 80_000)
    path = store.history_path()
    data = bytearray(path.read_bytes())
    page = len(data) // 2 // 4096 * 4096
    data[page : page + 4096] = b"\xff" * 4096
    path.write_bytes(data)
    assert store._is_damaged(path)


def _day() -> list:
    return store.load(24 * 3600, 1000, now = NOW + 80_000)["samples"]


def test_a_partly_damaged_file_keeps_the_readings_that_can_be_saved():
    _damage_a_page()
    assert len(_day()) > 500
    assert not store._is_damaged(store.history_path())


def _no_room(monkeypatch):
    usage = store.db_repair.shutil.disk_usage
    monkeypatch.setattr(
        store.db_repair.shutil, "disk_usage", lambda path: usage(path)._replace(free = 0)
    )


def test_a_repair_that_could_not_run_loses_nothing(studio_home, monkeypatch):
    _damage_a_page()
    backup = studio_home / "monitor_history.db.damaged-20260101-000000"
    backup.write_bytes(b"older")
    with monkeypatch.context() as full_disk:
        _no_room(full_disk)
        with pytest.raises(sqlite3.DatabaseError):
            _day()
        assert backup.exists()
        assert monitor_history.status()["oldest_at"] is not None
    assert len(_day()) > 500


def test_clear_works_when_the_repair_cannot(studio_home, monkeypatch):
    _damage_a_page()
    _no_room(monkeypatch)
    monitor_history.clear_history()
    assert monitor_history.status()["oldest_at"] is None
    assert list(studio_home.glob("monitor_history.db*")) == []


def test_a_busy_file_is_not_taken_for_a_damaged_one(monkeypatch):
    def busy():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "_repair", lambda: pytest.fail("repaired a busy file"))
    with pytest.raises(sqlite3.OperationalError):
        store._repairs(busy)()
