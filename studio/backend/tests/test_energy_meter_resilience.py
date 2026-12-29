# SPDX-License-Identifier: AGPL-3.0-only
"""Durability of the last good sample and isolation of the sampler from readers."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import sqlite3
import threading
from unittest.mock import patch

import pytest

from storage import sqlite_gate
from test_energy_durable_revision11 import _start
from test_energy_host import OWNER, setup
from utils import energy_usage
from utils.energy_store import Conflict, EnergyStore


def test_busy_checkpoint_then_final_observation_failure(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    _start(service)
    try:
        hw.step()
        service.tick()
        connect = sqlite_gate.connect
        with closing(connect(service.store.path)) as writer, monkeypatch.context() as m:
            writer.execute("BEGIN IMMEDIATE")
            m.setattr(
                sqlite_gate, "connect", lambda *a, **kw: connect(*a, **{**kw, "timeout": 0.01})
            )
            hw.complete(OWNER, "secret-request", 1, 2, 123)
            hw.window("owner", 1, 2, 123)
            hw.step()
            service.tick()
            assert service.view(OWNER)["error"]
        hw.step()
        with patch.object(hw, "host_energy_snapshot", side_effect = RuntimeError("final read")):
            service.stop()
    finally:
        service.stop()
    assert b"secret-request" not in service.store.pending.read_bytes()
    for _ in range(2):
        restored = reopen()
        _start(restored)
        try:
            view = restored.view(OWNER)
            assert view["totals"]["All time"]["tokens"] == 123
            assert view["host"]["rows"][0]["tokens"] == 123
            assert view["totals"]["All time"]["seconds"] == 6
        finally:
            restored.stop()


@pytest.mark.parametrize("from_constructor", [False, True])
def test_busy_start_recovers_without_a_second_lifespan(tmp_path, monkeypatch, from_constructor):
    from routes import energy
    from utils import paths

    monkeypatch.setattr(paths, "studio_root", lambda: tmp_path)
    monkeypatch.setattr(energy, "_directory", lambda: {})
    ready = threading.Event()
    real = EnergyStore.__init__ if from_constructor else EnergyStore.open_ledgers
    attempts = []

    def interrupted(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise sqlite3.OperationalError("database is locked")
        result = real(*args, **kwargs)
        ready.set()
        return result

    monkeypatch.setattr(
        EnergyStore, "__init__" if from_constructor else "open_ledgers", interrupted
    )

    async def run():
        service = energy.start_service(None, lambda: ({}, None))
        assert service is not None
        try:
            assert await asyncio.to_thread(ready.wait, 4)
        finally:
            await asyncio.to_thread(service.stop)
        assert not service.thread.is_alive()
        assert len(attempts) == 2

    asyncio.run(run())


def test_stop_cancels_busy_recovery(tmp_path, monkeypatch):
    from routes import energy
    from utils import paths

    monkeypatch.setattr(paths, "studio_root", lambda: tmp_path)
    monkeypatch.setattr(energy, "_directory", lambda: {})

    async def run():
        with patch.object(
            EnergyStore, "open_ledgers", side_effect = sqlite3.OperationalError("busy")
        ):
            service = energy.start_service(None, lambda: ({}, None))
            assert service is not None
            await asyncio.to_thread(service.stop)
            assert not service.thread.is_alive()

    asyncio.run(run())


@pytest.mark.parametrize("view", [True, False])
@pytest.mark.parametrize("slow", ["directory", "report"])
def test_slow_reader_does_not_block_meter_or_mix_snapshots(tmp_path, slow, view):
    hw, people, service, _ = setup(tmp_path)
    hw.window("x", 0.1, 1, 10)
    hw.step()
    service.tick()
    entered, release = threading.Event(), threading.Event()
    directory, report = service.directory, energy_usage.report

    def wait():
        if threading.current_thread().name.startswith("reader"):
            entered.set()
            assert release.wait(5)

    def users():
        if slow == "directory":
            wait()
        return directory()

    def delayed(*args, **kwargs):
        if slow == "report":
            wait()
        return report(*args, **kwargs)

    def read():
        if view:
            return service.view(OWNER)["host"]
        return service.usage(OWNER, "all", None, None, 1)

    service.directory = users
    hw.window("x", 0.1, 1, 23)
    hw.step()
    with (
        patch.object(energy_usage, "report", delayed),
        ThreadPoolExecutor(1, thread_name_prefix = "reader") as reader,
        ThreadPoolExecutor(1) as writer,
    ):
        result = reader.submit(read)
        try:
            assert entered.wait(3)
            if slow == "report":
                people.pop("x")
            writer.submit(service.tick).result(timeout = 2)
        finally:
            release.set()
        row = result.result()["rows"][0]
        assert row["tokens"] == 10
        if slow == "report":
            assert row["kind"] == "retired" and row["label"] == ""
    assert read()["rows"][0]["tokens"] == 33


def test_committed_delete_crossing_midnight_only_retries_the_read(tmp_path):
    start = datetime(2026, 1, 1, 23, 59, 56, tzinfo = timezone.utc)
    hw, _, service, reopen = setup(tmp_path, start = int(start.timestamp() * 1000))
    hw.window("x", 1, 2, 43)
    hw.step(3999)
    service.tick()
    report = energy_usage.report

    def crossing(*args, **kwargs):
        hw.step(2)
        return report(*args, **kwargs)

    with patch.object(energy_usage, "report", crossing):
        result = service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    assert result["today"] == "2026-01-02"
    assert result["revision"] == reopen().view(OWNER)["revision"] == 2
    assert result["host"] == {"rows": []}


def test_repeated_report_conflicts_do_not_repeat_committed_deletion(tmp_path):
    _, _, service, reopen = setup(tmp_path)
    with patch.object(service, "_usage_result", side_effect = Conflict) as reports:
        result = service.delete(OWNER, "0000-01-01", "9999-12-31", 1)
    assert reports.call_count == 2
    assert result["revision"] == reopen().view(OWNER)["revision"] == 2
    assert result["host"] == {"rows": [], "incomplete": True}


def test_concurrent_deletion_invalidates_usage_reply(tmp_path):
    hw, _, service, _ = setup(tmp_path)
    hw.window("x", 0.1, 1, 10)
    hw.step()
    service.tick()
    entered, release = threading.Event(), threading.Event()
    report = energy_usage.report

    def delayed(*args, **kwargs):
        if threading.current_thread().name.startswith("reader"):
            entered.set()
            assert release.wait(6)
        return report(*args, **kwargs)

    with (
        patch.object(energy_usage, "report", delayed),
        ThreadPoolExecutor(1, thread_name_prefix = "reader") as reader,
        ThreadPoolExecutor(1) as writer,
    ):
        result = reader.submit(service.usage, OWNER, "all", None, None, 1)
        try:
            assert entered.wait(3)
            writer.submit(service.delete, OWNER, "0000-01-01", "9999-12-31", 1).result(timeout = 3)
        finally:
            release.set()
        with pytest.raises(Conflict):
            result.result()
    assert service.usage(OWNER, "all", None, None, 2)["rows"] == []


def test_closed_month_aggregates_survive_alternating_ranges():
    class Counts(dict):
        reads = 0

        def items(self):
            self.reads += 1
            return super().items()

        def copy(self):
            self.reads += 1
            return super().copy()

    usage = Counts(x = [5, 2])
    days = {
        "2026-02-02": {"usage": usage, "usageIncomplete": True},
        "2026-02-05": {"usage": {"x": [2, 1]}},
        "2026-03-01": {"usage": {"x": [1, 0.1]}},
    }
    cache = {}
    for start in range(1, 8):
        result = energy_usage.report(
            dict(days = days),
            "2026-03-01",
            cache,
            {"x": ("Alice", True)},
            "custom",
            f"2026-01-{start:02}",
            "2026-03-01",
        )
        assert result["rows"][0]["tokens"] == 8
        assert result["incomplete"]
        if start == 1:
            first_reads = usage.reads
    assert usage.reads == first_reads
    # A range beginning inside February cannot use the entire month's total.
    partial = energy_usage.report(
        dict(days = days), "2026-03-01", cache, {}, "custom", "2026-02-05", "2026-03-01"
    )
    assert partial == {"rows": [dict(kind = "retired", label = "", tokens = 3, seconds = 1.1)]}


def test_damaged_date_visible_without_publishing_original(tmp_path):
    import json
    from utils.energy_store import LIVE

    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    with service.store.batch() as conn:
        conn.execute(
            "INSERT INTO energy_days(account,subject,day,totals) VALUES (?,?,?,?)",
            (OWNER[0], LIVE, "2024-01-01", "private corrupt bytes"),
        )
    service = reopen()
    view = service.view(OWNER)
    assert view["health"]["damaged"] == ["2024-01-01"]
    assert "private corrupt" not in json.dumps(view)
    assert b"private corrupt".hex() not in json.dumps(view)
    # First observation after restart establishes the baseline.
    service.tick()
    hw.step()
    service.tick()
    assert service.view(OWNER)["totals"]["All time"]["seconds"] == 6
    service.delete(OWNER, "2024-01-01", "2024-01-01", 1)
    assert "damaged" not in service.view(OWNER)["health"]
