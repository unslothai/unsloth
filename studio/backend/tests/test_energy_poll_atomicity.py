# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Failed reads, uncommitted writes and inactive ledgers cannot disturb live accounting."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import sqlite3
import threading

import pytest

from storage import sqlite_gate
from test_energy_durable_revision11 import _start
from test_energy_host import OWNER, setup
from utils import energy_usage
from utils.energy_store import LIVE


@pytest.mark.parametrize("midnight", [False, True])
def test_busy_lazy_day_retries_the_whole_poll(tmp_path, monkeypatch, midnight):
    start = datetime(2026, 1, 1, 23 if midnight else 8, 59, 54, tzinfo = timezone.utc)
    hw, _, service, reopen = setup(tmp_path, start = int(start.timestamp() * 1000))
    hw.step()
    service.tick()
    if midnight:
        # Seed both dates. Only the second day will need a lazy read at the fault.
        hw.step(6000)
        service.tick()
        hw.t -= 9000
    service = reopen()
    service.tick()
    if midnight:
        hw.step()
        service.tick()
    hw.window("owner", 0.1, 2, 123)
    hw.complete(OWNER, "reply", 0.1, 2, 123)
    hw.step(6000 if midnight else 3000)
    before = service.view(OWNER)
    connect = sqlite_gate.connect
    with closing(sqlite3.connect(service.store.path)) as writer, monkeypatch.context() as patch:
        writer.execute("PRAGMA locking_mode=EXCLUSIVE")
        writer.execute("BEGIN EXCLUSIVE")
        writer.execute("SELECT COUNT(*) FROM energy_days").fetchone()
        patch.setattr(
            sqlite_gate, "connect", lambda *a, **kw: connect(*a, **{**kw, "timeout": 0.01})
        )
        service.tick()
        failed = service.view(OWNER)
        assert failed["error"]
        assert failed["totals"] == before["totals"]
        assert failed["host"] == before["host"]
    hw.step()
    service.tick()
    for current in (service, reopen()):
        view = current.view(OWNER)
        assert not view["error"]
        total = view["totals"]["All time"]
        assert total["seconds"] == (21 if midnight else 9)
        assert total["kwh"] == pytest.approx(total["seconds"] * 200 / 3600000)
        assert total["tokens"] == total["pricedTokens"] == 123
        assert total["genCost"] == pytest.approx(1.9 * 200 * 8 / 3600000)
        assert view["totals"]["Generation"]["tokens"] == 123
        assert view["host"]["rows"][0]["tokens"] == 123
        assert view["host"]["rows"][0]["seconds"] == pytest.approx(1.9)


def test_failed_host_observation_does_not_consume_either_cursor(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    before = service.view(OWNER)
    hw.window("owner", 0.1, 2, 123)
    hw.complete(OWNER, "reply", 0.1, 2, 123)
    hw.step()
    observe = energy_usage.HostUsage.observe

    def fail_after_observation(*args):
        observe(*args)
        raise sqlite3.OperationalError("read interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(energy_usage.HostUsage, "observe", fail_after_observation)
        service.tick()
        failed = service.view(OWNER)
        assert failed["error"]
        assert failed["totals"] == before["totals"]
        assert failed["host"] == before["host"]
    hw.step()
    service.tick()
    view = reopen().view(OWNER)
    assert view["host"]["rows"][0]["tokens"] == 123
    assert view["totals"]["All time"]["tokens"] == 123
    assert view["totals"]["All time"]["seconds"] == 9


def test_rejected_checkpoint_survives_failed_final_read(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    _start(service)
    try:
        hw.step()
        service.tick()
        hw.window("owner", 0.1, 2, 123)
        hw.complete(OWNER, "reply", 0.1, 2, 123)
        hw.step()
        with service.store.batch() as conn:
            conn.execute(
                "CREATE TRIGGER reject BEFORE INSERT ON energy_days "
                "BEGIN SELECT RAISE(FAIL, 'test transient failure'); END"
            )
        service.tick()
        assert service.view(OWNER)["error"]
        with service.store.batch() as conn:
            conn.execute("DROP TRIGGER reject")
        hw.step()

        def unavailable(*args):
            raise RuntimeError("final read failed")

        with monkeypatch.context() as patch:
            patch.setattr(hw, "host_energy_snapshot", unavailable)
            service.stop()
    finally:
        service.stop()
    restored = reopen()
    _start(restored)
    try:
        view = restored.view(OWNER)
        assert view["health"]["unclean"]
        assert view["totals"]["All time"]["seconds"] == 6
        assert view["totals"]["All time"]["tokens"] == 123
        assert view["host"]["rows"][0]["tokens"] == 123
    finally:
        restored.stop()


def test_cold_inactive_reader_does_not_hold_the_sampling_lock(tmp_path, monkeypatch):
    hw, _, service, _ = setup(tmp_path)
    service.store.save(("x", LIVE), service.store.load(("owner", LIVE)), 0)
    hw.step()
    entered, release, sampled = threading.Event(), threading.Event(), threading.Event()
    load = service.store.load

    def slow(scope, **kwargs):
        if scope[0] == "x":
            entered.set()
            assert release.wait(5)
        return load(scope, **kwargs)

    def sample():
        sampled.set()
        return hw.sample()

    monkeypatch.setattr(service.store, "load", slow)
    service.sampler = sample
    with ThreadPoolExecutor(max_workers = 2) as pool:
        read = pool.submit(service.view, ("x", "Alice"))
        try:
            assert entered.wait(5)
            tick = pool.submit(service.tick)
            assert sampled.wait(2)
        finally:
            release.set()
        view = read.result()
        tick.result()
    assert not view["plan"]["enabled"]
    assert "host" not in view
    assert service.view(OWNER)["totals"]["All time"]["seconds"] == 3


def test_zero_length_day_is_reported_as_corrupt(tmp_path):
    _, _, service, reopen = setup(tmp_path)
    with service.store.batch() as conn:
        conn.execute("INSERT INTO energy_days VALUES(?,?,?,?)", ("owner", LIVE, "2024-06-07", ""))
    assert reopen().view(OWNER)["health"]["damaged"] == ["2024-06-07"]


def test_missing_cursor_cannot_commit_a_partial_poll(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("owner", 0.1, 2, 123)
    hw.complete(OWNER, "reply", 0.1, 2, 123)
    hw.step()
    reader = hw.energy_snapshot

    def incomplete(*args):
        data = reader(*args)
        del data["cursor"]
        return data

    with monkeypatch.context() as patch:
        patch.setattr(hw, "energy_snapshot", incomplete)
        service.tick()
        view = service.view(OWNER)
        assert view["error"]
        assert view["totals"]["All time"]["seconds"] == 0
        assert not view["host"]["rows"]
    hw.step()
    service.tick()
    view = reopen().view(OWNER)
    assert view["totals"]["All time"]["tokens"] == 123
    assert view["totals"]["All time"]["seconds"] == 6
    assert view["host"]["rows"][0]["tokens"] == 123


def test_cold_inactive_reader_yields_to_a_concurrent_edit(tmp_path, monkeypatch):
    _, _, service, _ = setup(tmp_path)
    scope = ("x", "Alice")
    original = service.store.load(("owner", LIVE))
    service.store.save(("x", LIVE), original, 0)
    loaded, release = threading.Event(), threading.Event()
    load = service.store.load

    def delayed(*args, **kwargs):
        disk = load(*args, **kwargs)
        if not loaded.is_set():
            loaded.set()
            assert release.wait(5)
        return disk

    monkeypatch.setattr(service.store, "load", delayed)
    with ThreadPoolExecutor(max_workers = 1) as pool:
        read = pool.submit(service.view, scope)
        try:
            assert loaded.wait(5)
            service.configure(scope, dict(original["plan"], enabled = False, extra = 20), "UTC", 1)
        finally:
            release.set()
        result = read.result()
    assert result["revision"] == 2
    assert result["plan"]["extra"] == 20
    assert result["ownerOnly"]


def test_poll_does_not_copy_or_scan_the_day_index(tmp_path):
    class Index(dict):
        def forbidden(self):
            pytest.fail("walked the whole history")

        copy = __iter__ = keys = items = values = forbidden

    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    book = service.meters[("owner", LIVE)].disk["history"]
    book["days"] = Index(book["days"])
    hw.step()
    service.tick()
    assert reopen().view(OWNER)["totals"]["All time"]["seconds"] == 6


def test_failed_delete_after_new_sample_does_not_detach_midnight_quote(tmp_path, monkeypatch):
    start = datetime(2026, 1, 1, 23, 59, 58, tzinfo = timezone.utc)
    hw, _, service, reopen = setup(tmp_path, start = int(start.timestamp() * 1000))
    hw.window("owner", 0.1, 2.5, 123)
    hw.complete(OWNER, "reply", 0.1, 2.5, 123)
    hw.step()
    service.tick()
    hw.step(86400000)
    service.tick()
    before = service.view(OWNER)["totals"]["All time"]
    assert before["pricedTokens"] == 123
    # Another day holds a midnight quote, untouched by the intervening poll.
    hw.step()

    def rejected(*args, **kwargs):
        raise OSError("transaction interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(service.store, "save", rejected)
        with pytest.raises(OSError):
            service.delete(OWNER, "2026-01-01", "2026-01-01", 1)
    # A date change invalidates cached totals and exposes any leaked mutation.
    hw.step(86400000)
    assert service.view(OWNER)["totals"]["All time"] == before
    assert reopen().view(OWNER)["totals"]["All time"] == before


@pytest.mark.parametrize("account", ["owner", "x"])
@pytest.mark.parametrize("correction", [-990, 990])
def test_host_tariff_uses_queued_completion_across_clock_change(tmp_path, account, correction):
    start = datetime(2026, 1, 1, 1, 0, 56, 500000, tzinfo = timezone.utc)
    hw, _, service, reopen = setup(tmp_path, start = int(start.timestamp() * 1000))
    # A reply spanning the 01:01 tariff boundary is delivered between the
    # first sample and the cursor read. The wall clock changes afterwards.
    hw.window(account, 3.005, 3.7, 50)
    rows = [hw.requests[-1]]
    if account == "owner":
        hw.complete(OWNER, "reply", 3.005, 3.7, 50)
        rows.append(hw.events[OWNER][-1])
    for row in rows:
        row.update(
            started_monotonic = (hw.mono + 3005) / 1000,
            finished_monotonic = (hw.mono + 3700) / 1000,
        )
    hw.step()
    service.tick()
    hw.step()
    hw.t += correction
    service.tick()
    for reader in (service, reopen()):
        view = reader.view(OWNER)
        total = view["totals"]["All time"]
        assert total["seconds"] == 6
        assert total["kwh"] == pytest.approx(1200 / 3600000)
        assert total["cost"] == pytest.approx((3.5 * 2 + 2.5 * 8) * 200 / 3600000)
        assert view["host"]["rows"][0]["tokens"] == 50
        assert view["host"]["rows"][0]["seconds"] == pytest.approx(0.695)
