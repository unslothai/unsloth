# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Boundaries between the telemetry reader, the writer and the next backend."""

from contextlib import closing
from copy import deepcopy
import json
import threading

import pytest

from storage import sqlite_gate
from test_energy_host import OWNER, PLAN, setup
from utils.energy_store import LIVE


@pytest.mark.parametrize("clock", ["wall", "monotonic"])
def test_submillisecond_completion_and_later_starts_use_one_cutoff(tmp_path, clock):
    hw, _, service, reopen = setup(tmp_path)
    hw.complete(OWNER, "owner", 1, 3.00025, 123)
    hw.window("owner", 1, 3.00025, 123)
    hw.complete(OWNER, "late", 3.00075, 3.1, 17)
    hw.window("owner", 3.00075, 3.1, 17)
    hw.window("x", 3.1, 3.2, 5)
    hw.window("y", 2, 3.2, 19)
    if clock == "monotonic":
        for row in [*hw.requests, *hw.events[OWNER]]:
            row.update(
                started_monotonic = hw.mono / 1000 + (row["started_at"] - hw.t / 1000),
                finished_monotonic = hw.mono / 1000 + (row["finished_at"] - hw.t / 1000),
            )
    hw.step()
    service.final_sampler = lambda: dict(hw.sample(), cutoff = hw.t + 0.5, monoCutoff = hw.mono + 0.5)
    service.tick(finalize = True)
    for instance in (service, reopen(), reopen()):
        view = instance.view(OWNER)
        assert view["totals"]["Today"]["tokens"] == 123
        assert view["totals"]["Generation"]["tokens"] == 123
        assert [(r["label"], r["tokens"], r["seconds"]) for r in view["host"]["rows"]] == [
            ("admin", 123, pytest.approx(2, abs = 0.001)),
            ("Bob", 0, pytest.approx(1, abs = 0.001)),
        ]


@pytest.mark.parametrize("drift", [-3500, -500, 500])
def test_monotonic_future_checkpoint_survives_wall_clock_correction(tmp_path, drift):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("owner", 1, 3.010 + drift / 1000, 123)
    hw.complete(OWNER, 0, 1, 3.010 + drift / 1000, 123)
    for row in (hw.requests[-1], hw.events[OWNER][-1]):
        row.update(started_monotonic = hw.mono / 1000 + 1, finished_monotonic = hw.mono / 1000 + 3.01)
    hw.step()

    def delayed():
        point = hw.sample()
        hw.step(15)
        hw.t += drift
        return point

    service.sampler = delayed
    service.tick()
    view = reopen().view(OWNER)
    assert view["host"]["rows"][0]["tokens"] == 123
    assert view["totals"]["All time"]["tokens"] == 123
    assert view["totals"]["Generation"]["tokens"] == 123
    assert view["totals"]["All time"]["pricedTokens"] == 0


def _start(service):
    # Wait until the writer has acquired the lease and established the initial sensor baseline.
    first_tick = threading.Event()
    tick = service.tick

    def observed(*args, **kwargs):
        tick(*args, **kwargs)
        first_tick.set()

    service.tick = observed
    service.interval = 300
    service.start()
    if not first_tick.wait(5):
        service.stop()
        pytest.fail("No baseline")


def _block_shutdown(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    store = service.store
    _start(service)
    try:
        hw.complete(OWNER, "secret-request-id", 1, 2, 123)
        hw.window("owner", 1, 2, 123)
        hw.window("x", 1, 1.5, 5)
        hw.step()
        connect = sqlite_gate.connect
        with closing(connect(store.path)) as writer, monkeypatch.context() as patch:
            writer.execute("BEGIN IMMEDIATE")
            patch.setattr(
                sqlite_gate, "connect", lambda *a, **kw: connect(*a, **{**kw, "timeout": 0.01})
            )
            service.stop()
            assert service.view(OWNER)["error"]
    finally:
        service.stop()
    assert not service.thread.is_alive()
    return hw, store, reopen


@pytest.mark.parametrize("stale", [False, True])
def test_busy_shutdown_recovers_once_under_writer_lease(tmp_path, monkeypatch, stale):
    hw, store, reopen = _block_shutdown(tmp_path, monkeypatch)
    journal = store.path.with_suffix(".pending")
    payload = journal.read_bytes()
    assert b"secret-request-id" not in payload and b"Alice" not in payload
    if stale:
        # A newer writer has already edited the ledger. An old sidecar must not undo the edit.
        reopen().configure(OWNER, dict(PLAN, rates = ["2", "7"]), "UTC", 1)
    for attempt in range(2):
        if attempt:
            # Simulate an interruption after COMMIT but before cleaning the old sidecar.
            journal.write_bytes(payload)
        service = reopen()
        _start(service)
        try:
            view = service.view(OWNER)
            assert not view["error"]
            if stale:
                assert view["plan"]["rates"] == ["2", "7"]
                assert view["totals"]["All time"]["tokens"] == 0
                assert not view["host"]["rows"]
            else:
                assert not view["health"].get("unclean")
                assert view["totals"]["All time"]["tokens"] == 123
                # The first restored session adds another three measured seconds
                # before its own clean stop. A stale replay must preserve these too.
                assert view["totals"]["All time"]["seconds"] == 3 * (attempt + 1)
                assert sum(r["tokens"] for r in view["host"]["rows"]) == 128
                assert view["totals"]["All time"]["cost"] == pytest.approx(
                    200 * (18 + 24 * attempt) / 3600000
                )
            hw.step()
        finally:
            service.stop()
        assert not journal.exists()


def test_unreadable_final_batch_retained_and_reported(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 1, 2, 4)
    hw.step()
    service.tick()
    journal = service.store.path.with_suffix(".pending")
    journal.write_bytes(b'{"entries": [')
    restored = reopen()
    _start(restored)
    try:
        view = restored.view(OWNER)
        assert view["health"]["unclean"]
        assert view["host"]["rows"][0]["tokens"] == 4
        assert [p.read_bytes() for p in tmp_path.glob("host.pending.invalid-*")] == [
            b'{"entries": ['
        ]
    finally:
        restored.stop()


def test_recovery_failure_preserves_batch_for_another_attempt(tmp_path, monkeypatch):
    hw, store, reopen = _block_shutdown(tmp_path, monkeypatch)
    journal = store.path.with_suffix(".pending")
    payload = journal.read_bytes()
    service = reopen()
    with monkeypatch.context() as patch:

        def fail(*args, **kwargs):
            raise OSError("transaction interrupted")

        patch.setattr(store, "save", fail)
        with pytest.raises(OSError):
            service.start()
    assert journal.read_bytes() == payload
    recovered = reopen()
    _start(recovered)
    try:
        assert recovered.view(OWNER)["totals"]["All time"]["tokens"] == 123
    finally:
        recovered.stop()


def test_failed_final_observation_never_replaces_the_prior_recovery_marker(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    _start(service)
    try:
        hw.complete(OWNER, "deferred", 3.01, 3.10, 123)
        hw.window("owner", 3.01, 3.10, 123)
        hw.step()
        service.tick()
        assert reopen().view(OWNER)["totals"]["All time"]["tokens"] == 123
        hw.step()

        def fail(*args):
            raise RuntimeError("final sensor failure")

        with monkeypatch.context() as patch:
            patch.setattr(hw, "host_energy_snapshot", fail)
            service.stop()
    finally:
        service.stop()
    restored = reopen()
    _start(restored)
    try:
        view = restored.view(OWNER)
        assert view["totals"]["All time"]["tokens"] == 123
        assert view["host"]["rows"][0]["tokens"] == 123
        assert view["health"]["unclean"]
    finally:
        restored.stop()


def test_interrupted_session_warns_once_and_preserves_history(tmp_path):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 1, 2, 4)
    hw.step()
    service.tick()
    service.store.path.with_suffix(".pending").write_text("{}", encoding = "utf-8")
    for expected in [True, False]:
        restored = reopen()
        _start(restored)
        try:
            view = restored.view(OWNER)
            assert bool(view["health"].get("unclean")) is expected
            assert view["host"]["rows"][0]["tokens"] == 4
            hw.step()
        finally:
            restored.stop()


@pytest.mark.parametrize("bad", [None, [-1, 200], [2], [True, 1], [1, -2], [1, 1e100]])
def test_damaged_user_rows_preserve_billing_and_other_accounts(tmp_path, bad):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 0, 2, 7)
    hw.window("y", 0, 1, 9)
    hw.step()
    service.tick()
    with service.store.batch() as conn:
        row = json.loads(conn.execute("SELECT totals FROM energy_days").fetchone()[0])
        if bad is None:
            row["usage"] = None
        else:
            row["usage"]["x"] = bad
        conn.execute("UPDATE energy_days SET totals=?", (json.dumps(row),))
    opened = reopen()
    current = opened.view(OWNER)
    assert current["host"]["incomplete"]
    assert current["totals"]["All time"]["seconds"] == 3
    assert [s["tokens"] for s in current["host"]["rows"]] == ([] if bad is None else [9])
    opened.tick()
    hw.window("x", 0, 1, 10)
    hw.step()
    opened.tick()
    after = reopen().view(OWNER)
    assert after["host"]["incomplete"]
    assert [s["tokens"] for s in after["host"]["rows"]] == ([10] if bad is None else [10, 9])
    assert after["totals"]["All time"]["seconds"] == 6


def test_bad_archive_pair_isolated_from_valid_users(tmp_path):
    hw, people, service, _ = setup(tmp_path)
    hw.window("x", 0, 1, 9)
    hw.step()
    service.tick()
    service.configure(OWNER, dict(PLAN, currency = "EUR"), "UTC", 1, archive = True)
    store = service.store
    key = store.archives(OWNER[0])[0]["id"]
    with store.batch() as conn:
        row = json.loads(conn.execute("SELECT totals FROM energy_archive_days").fetchone()[0])
        row["usage"]["y"] = [5]
        conn.execute("UPDATE energy_archive_days SET totals=?", (json.dumps(row),))
    item = store.archive_page(OWNER[0], key, None, None, 0, 10, people = people)["days"][0]
    assert item["incomplete"] and item["kwh"] > 0
    assert [r["tokens"] for r in item["rows"]] == [9]


def test_delete_copies_only_mutated_days_and_rolls_back_crossing(tmp_path, monkeypatch):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    meter = service.meters[(OWNER[0], LIVE)]
    days = meter.disk["history"]["days"]
    day = next(iter(days.values()))
    days["2025-01-01"] = deepcopy(day)
    untouched = days["2025-01-02"] = deepcopy(day)
    crossing = days["2025-01-03"] = deepcopy(day)
    crossing["sum"].update(
        tokens = 2,
        pricedTokens = 2,
        carriedTokens = 1,
        genCost = 0.01,
        genSeconds = 1,
        crossing = dict(first = "2025-01-01", tokens = 2, carried = 1, cost = 0.01, seconds = 1),
    )
    meter.dirty.update(days)
    service.tick()
    original = deepcopy(days)

    def fail(*args, **kwargs):
        raise OSError("transaction interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(service.store, "save", fail)
        with pytest.raises(OSError):
            service.delete(OWNER, "2025-01-01", "2025-01-01", 1)
    assert days == original
    service.delete(OWNER, "2025-01-01", "2025-01-01", 1)
    changed = service.meters[(OWNER[0], LIVE)].disk["history"]["days"]
    assert changed["2025-01-02"] is untouched
    assert "crossing" not in changed["2025-01-03"]["sum"]
    assert crossing["sum"]["pricedTokens"] == 2
    assert "2025-01-01" not in changed
    assert reopen().view(OWNER)["totals"]["All time"]["pricedTokens"] == 0
