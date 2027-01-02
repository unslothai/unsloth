# SPDX-License-Identifier: AGPL-3.0-only
"""Cold daily diagnostics, damaged rows and final deltas in disposable databases."""

import json
from copy import deepcopy

import pytest

from test_energy_host import OWNER, setup
from test_energy_math import PLAN, T, new_book, point, tick
from utils.energy_store import LIVE, EnergyStore

SCOPE = (OWNER[0], LIVE)
DAY = "2026-01-02"


def _meter(tmp_path):
    store = EnergyStore(tmp_path / "meter.sqlite3")
    book = new_book()
    tick(book, point(0), point(1000, gpuTrace = [(T, 40), (T + 1000, 40)]))
    tick(book, point(1000, gpu = None), point(2000))
    store.save(SCOPE, dict(plan = PLAN, timezone = "UTC", revision = 1, history = book), 0)
    return store


def _raw(store, day = DAY):
    with store.batch() as conn:
        return conn.execute(
            "SELECT totals FROM energy_days WHERE account=? AND subject=? AND day=?",
            (*SCOPE, day),
        ).fetchone()[0]


@pytest.mark.parametrize("bad", ['{"sum":', "null", '{"sum":{},"run":{},"session":"s"}'])
def test_bad_old_day_is_isolated_and_new_readings_continue(tmp_path, bad):
    hw, _, service, reopen = setup(tmp_path)
    hw.step()
    service.tick()
    with service.store.batch() as db:
        db.execute("INSERT INTO energy_days VALUES (?,?,?,?)", (*SCOPE, "2024-01-02", bad))
    service = reopen()
    damaged = service.view(OWNER)
    assert damaged["totals"]["All time"]["incomplete"]
    assert "_damaged" not in json.dumps(damaged)
    service.tick()
    hw.step()
    service.tick()
    report = reopen().view(OWNER)
    assert report["totals"]["Today"]["seconds"] == 6
    assert report["totals"]["All time"]["seconds"] == 6
    assert report["totals"]["All time"]["incomplete"]
    assert report["host"]["incomplete"]
    assert _raw(service.store, "2024-01-02") == bad


def test_rewriting_bad_day_keeps_original_and_incomplete_signal(tmp_path):
    store = _meter(tmp_path)
    raw = _raw(store)[:-8]
    with store.batch() as db:
        db.execute("UPDATE energy_days SET totals=?", (raw,))
    state = store.load(SCOPE, recover = True)
    tick(state["history"], point(2000), point(5000))
    store.save(SCOPE, state, 1)
    restored = store.load(SCOPE)["history"]["days"][DAY]
    assert restored["sum"]["incomplete"] and restored["sum"]["seconds"] == 3
    assert restored["usageIncomplete"]
    assert bytes.fromhex(restored["_damaged"]).decode() == raw


def test_details_loaded_only_on_demand_and_survive_lazy_roundtrip(tmp_path):
    store = _meter(tmp_path)
    expected = store.load(SCOPE)["history"]["days"][DAY]
    assert expected["interpolations"] and expected["gaps"]
    disk = store.load(SCOPE, lazy = True)
    day = disk["history"]["days"][DAY]
    assert "interpolations" not in day and "gaps" not in day
    selected = store.details(day)
    assert selected == expected
    assert "interpolations" not in day and "gaps" not in day
    store.save(SCOPE, disk, 1)
    assert store.load(SCOPE)["history"]["days"][DAY] == expected


def test_late_write_merges_details_without_mutating_previous_view(tmp_path):
    store = _meter(tmp_path)
    before = store.load(SCOPE, lazy = True)
    disk = deepcopy(before)
    tick(disk["history"], point(2000), point(3000, gpuTrace = [(T + 2000, 40), (T + 3000, 40)]))
    assert "interpolations" not in before["history"]["days"][DAY]
    store.save(SCOPE, disk, 1)
    row = store.load(SCOPE)["history"]["days"][DAY]
    assert [entry["start"] for entry in row["interpolations"]] == [T, T + 2000]
    assert [entry["start"] for entry in row["gaps"]] == [T + 1000]


def test_writer_cannot_erase_details_when_the_lazy_read_fails(tmp_path):
    store = _meter(tmp_path)
    disk = store.load(SCOPE, lazy = True)
    raw = _raw(store)
    with store.batch() as db:
        db.execute("UPDATE energy_days SET totals = ?", (raw[:-4],))
    with pytest.raises(ValueError):
        store.save(SCOPE, disk, 1)
    assert _raw(store) == raw[:-4]


def test_deferred_recovery_preserves_future_completion_and_prior_day_totals(tmp_path):
    store = _meter(tmp_path)
    disk = store.load(SCOPE, lazy = True)
    book = disk["history"]
    book["_future"] = [
        dict(
            id = "private-id",
            started_at = (T + 2100) / 1000,
            finished_at = (T + 2200) / 1000,
            completion_tokens = 13,
        )
    ]
    book["_host_pending"] = {DAY: dict(usage = {"owner": [13, 0.1]})}
    store.defer([(SCOPE, disk, set(), False)], T + 3000, True)
    assert "private-id" not in store.pending.read_text()
    for _ in range(2):
        store.recover_session()
        row = store.load(SCOPE, recover = True)["history"]["days"][DAY]
        assert row["sum"]["tokens"] == 13
        assert row["usage"]["owner"] == [13, 0.1]
        assert row["interpolations"] and row["gaps"]
    assert "usage" not in book["days"][DAY]


def test_serialized_data_cannot_inject_internal_private_markers(tmp_path):
    store = _meter(tmp_path)
    raw = json.loads(_raw(store))
    raw["_details"] = "unused"
    raw.pop("quality")
    raw.pop("interpolations")
    raw["sum"]["missing"] = 0
    with store.batch() as conn:
        conn.execute("UPDATE energy_days SET totals=?", (json.dumps(raw),))
    for lazy in (False, True):
        stored = store.load(SCOPE, lazy = lazy)
        day = stored["history"]["days"][DAY]
        assert "_details" not in store.details(day)
        tick(stored["history"], point(2000), point(3000))
        assert day["sum"]["seconds"] == 2


def test_recovery_keeps_opaque_quarantine_only_in_sqlite(tmp_path):
    store = _meter(tmp_path)
    raw = '{"broken":"private-contents"'
    with store.batch() as conn:
        conn.execute("UPDATE energy_days SET totals=?", (raw,))
    disk = store.load(SCOPE, lazy = True)
    tick(disk["history"], point(2000), point(4000))
    store.defer([(SCOPE, disk, {DAY}, False)], T + 4000, False)
    sidecar = store.pending.read_text(encoding = "utf-8")
    assert "private-contents" not in sidecar and raw.encode().hex() not in sidecar
    store.recover_session()
    repaired = store.load(SCOPE)
    row = repaired["history"]["days"][DAY]
    assert row["sum"]["seconds"] == 2
    assert row["sum"]["incomplete"]
    assert bytes.fromhex(row["_damaged"]).decode() == raw
    archive = dict(repaired, revision = 2, history = new_book(), plan = dict(PLAN, currency = "EUR"))
    store.save(SCOPE, archive, 1, archive = repaired)
    with store.batch() as conn:
        sealed = json.loads(conn.execute("SELECT totals FROM energy_archive_days").fetchone()[0])
    assert bytes.fromhex(sealed["_damaged"]).decode() == raw
    summary = store.archives(OWNER[0])[0]
    assert "_damaged" not in json.dumps(summary)


@pytest.mark.parametrize("column", ["run", "session"])
def test_broken_session_keeps_settled_totals_and_users(tmp_path, column):
    hw, _, service, reopen = setup(tmp_path)
    hw.window("x", 1, 2, 100)
    hw.step()
    service.tick()
    store = service.store
    today = service.view(OWNER)["today"]
    raw = json.dumps(dict(json.loads(_raw(store, today)), **{column: None}))
    with store.batch() as db:
        db.execute("UPDATE energy_days SET totals=?", (raw,))
    for lazy in (True, False):
        row = store.load(SCOPE, lazy = lazy)["history"]["days"][today]
        assert row["sum"]["seconds"] == 3
        assert row["sum"]["cost"] == pytest.approx(200 * (2 + 8 * 2) / 3600000)
        assert row["usage"]["x"] == [100, 1]
        assert row["run"]["seconds"] == 0
    assert _raw(store, today) == raw
    service = reopen()
    assert service.view(OWNER)["health"]["damaged"] == [today]
    service.tick()
    hw.step()
    service.tick()
    after = reopen().view(OWNER)
    assert after["totals"]["Today"]["seconds"] == 6
    assert after["host"]["rows"][0]["tokens"] == 100
    assert bytes.fromhex(json.loads(_raw(store, today))["_damaged"]).decode() == raw


def test_bad_tariff_at_startup_does_not_stop_sampling_after_repair(tmp_path):
    from test_energy_host import PLAN as repaired

    hw, _, service, reopen = setup(tmp_path)
    with service.store.batch() as db:
        db.execute("UPDATE energy_meters SET plan='{'")
    service = reopen()
    service.interval = 0.01
    service.start()
    try:
        result = service.view(OWNER)
        assert result["damagedPlan"] and result["plan"]["currency"] == "XXX"
        service.configure(OWNER, repaired, "UTC", 1)
        hw.step()
        for _ in range(100):
            if service.view(OWNER)["totals"]["Today"]["seconds"] == 3:
                break
            service.closed.wait(0.01)
        assert service.thread.is_alive()
        assert service.view(OWNER)["totals"]["Today"]["seconds"] == 3
    finally:
        service.stop()
