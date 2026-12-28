# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bounded server-only diagnostics follow the same clock and boundaries as missing time."""

import json
from datetime import timedelta, timezone

import pytest

from test_energy_math import PLAN, T, UTC, point, request, tick
from test_energy_store import MIDNIGHT, OWNER, _pending
from utils.energy_math import erase, new_book
from utils.energy_store import EnergyStore, validate_import

DAY = "2026-01-02"
PREVIOUS = "2026-01-01"


@pytest.mark.parametrize(
    "mode,cpu,gpu,reason",
    [
        ("both", None, 40, "cpu"),
        ("both", 100, None, "gpu"),
        ("both", None, None, "both"),
        ("cpu", None, None, "cpu"),
        ("gpu", None, None, "gpu"),
        ("cpu", 100, None, None),
        ("gpu", None, 40, None),
    ],
)
def test_only_missing_billed_devices_generate_an_episode(mode, cpu, gpu, reason):
    book = new_book()
    tick(book, point(0, cpu = cpu, gpu = gpu), point(3000), plan = dict(PLAN, mode = mode))
    row = book["days"][DAY]
    assert row["sum"]["missing"] == row["run"]["missing"] == (3 if reason else 0)
    if reason:
        assert row["gaps"] == [dict(start = T, end = T + 3000, seconds = 3, reason = reason)]
    else:
        assert not row.get("gaps")


def test_unpriced_estimated_and_intentionally_disabled_time_have_no_gaps():
    book = new_book()
    before = point(0, cpuTrace = [(T - 2000, 100), (T, 100)])
    tick(book, before, point(6000), plan = dict(PLAN, rates = [""]), finalize = True)
    tick(book, point(60000), point(63000))
    row = book["days"][DAY]
    assert row["sum"]["estimated"] and row["sum"]["unpriced"] > 0
    assert row["sum"]["seconds"] == 9 and row["sum"]["missing"] == 0
    assert not row.get("gaps")


def test_group_across_request_edges_and_polls_but_split_when_mode_changes():
    book = new_book()
    events = [request(i + 0.125, 1500 + i + 0.125, 1, str(i)) for i in range(1000)]
    mid = point(3000, cpu = None, gpu = None)
    tick(book, point(0, cpu = None, gpu = None), mid, events)
    tick(
        book,
        mid,
        point(6000),
        plan = dict(PLAN, mode = "gpu"),
        edits = [dict(at = T + 4500, before = PLAN)],
    )
    row = book["days"][DAY]
    assert row["sum"]["tokens"] == 1000 and row["sum"]["pricedTokens"] == 0
    assert row["sum"]["missing"] == pytest.approx(6)
    assert row["gaps"] == [
        dict(start = T, end = T + 4500, seconds = pytest.approx(4.5), reason = "both"),
        dict(start = T + 4500, end = T + 6000, seconds = 1.5, reason = "gpu"),
    ]


@pytest.mark.parametrize("duration,reason", [(3000, "gpu"), (21000, "pause")])
def test_split_on_local_midnight_with_monotonic_drift(duration, reason):
    book = new_book()
    midnight = -5 * 3600000
    start = point(midnight - 1000, gpu = None)
    end = point(midnight - 1000 + duration)
    end["mono"] += 600
    tick(book, start, end, tz = timezone(timedelta(hours = 5)))
    for day, left, right in ((PREVIOUS, start["t"], T + midnight), (DAY, T + midnight, end["t"])):
        row = book["days"][day]
        assert row["gaps"] == [
            dict(start = left, end = right, seconds = row["sum"]["missing"], reason = reason)
        ]
        assert row["sum"]["missing"] == pytest.approx((right - left) * (1 + 600 / duration) / 1000)


@pytest.mark.parametrize("jump", [-3600000, 3600000])
def test_time_correction_reports_only_elapsed_seconds(jump):
    book = new_book()
    after = dict(point(10000), mono = 3000)
    tick(book, dict(point(10000 - jump), mono = 0), after)
    assert book["days"][DAY]["gaps"] == [
        dict(start = T + 7000, end = T + 10000, seconds = 3, reason = "clock")
    ]


def test_bounded_history_survives_reload_then_erase_removes_it(tmp_path):
    path = tmp_path / "test.db"
    db = EnergyStore(path)
    book = new_book()
    for i in range(300):
        tick(book, point(2000 * i, gpu = None), point(2000 * i + 1000))
        tick(book, point(2000 * i + 1000), point(2000 * i + 2000))
    disk = dict(history = book, plan = PLAN, timezone = "UTC", revision = 1)
    db.save(OWNER, disk, 0)
    loaded = EnergyStore(path).load(OWNER, recover = True)
    row = loaded["history"]["days"][DAY]
    assert row["sum"]["seconds"] == row["sum"]["missing"] == 300
    assert row["gapsTruncated"] is True and len(row["gaps"]) == 128
    assert [g["start"] for g in row["gaps"]] == [T + i * 2000 for i in range(172, 300)]
    erase(loaded["history"], DAY, DAY, T + 600000, UTC)
    db.save(OWNER, dict(loaded, revision = 2), 1, delete_range = (DAY, DAY))
    assert not EnergyStore(path).load(OWNER, recover = True)["history"]["days"]


@pytest.mark.parametrize("deleted", ["2025-12-31", PREVIOUS])
def test_recovery_records_only_the_remaining_unsettled_range_once(tmp_path, deleted):
    path = tmp_path / "test.db"
    db = EnergyStore(path)
    disk = _pending(start = -2000, stop = 1000, stamp = -1000, mono = 1600)
    erase(disk["history"], deleted, deleted, MIDNIGHT + 1000, UTC)
    db.save(OWNER, disk, 0, delete_range = (deleted, deleted))
    assert not any(row.get("gaps") for row in db.load(OWNER)["history"]["days"].values())
    recovered = EnergyStore(path).load(OWNER, recover = True)
    days = recovered["history"]["days"]
    assert deleted not in days and len(days) == 1
    row = next(iter(days.values()))
    left = MIDNIGHT - 1000 if deleted == PREVIOUS else MIDNIGHT
    assert row["gaps"] == [
        dict(start = left, end = left + 1000, seconds = pytest.approx(1.2), reason = "recovery")
    ]
    db.save(OWNER, recovered, 1)
    assert EnergyStore(path).load(OWNER, recover = True)["history"]["days"] == days


def test_import_cannot_forge_gaps_or_checkpoint_time(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    disk = _pending()
    h = disk["history"]
    h["_savedAt"] = T
    h["days"][PREVIOUS].update(gaps = [dict(reason = "fake")], gapsTruncated = True)
    checked = validate_import(disk)
    assert "_savedAt" not in checked["history"]
    assert set(checked["history"]["days"][PREVIOUS]) == {"sum", "run", "session"}
    db.save(OWNER, disk, 0, replace_days = True)
    assert db.load(OWNER, recover = True) == checked
    db.save(OWNER, dict(disk, revision = 2), 1, replace_days = True, saved_at = T + 1)
    assert db.load(OWNER)["history"]["_savedAt"] == T + 1


def test_save_time_is_an_optional_server_millisecond_timestamp(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    disk = _pending()
    db.save(OWNER, disk, 0, saved_at = T)
    for invalid in [True, -1, 1.25, 253402300800000, "fake"]:
        with pytest.raises(ValueError):
            db.save(OWNER, disk, 1, saved_at = invalid)
    assert db.load(OWNER, recover = True)["history"]["_savedAt"] == T


def test_damaged_diagnostics_preserve_totals_and_next_tick(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    book = new_book()
    tick(book, point(0, gpu = None), point(3000))
    db.save(OWNER, dict(history = book, plan = PLAN, timezone = "UTC", revision = 1), 0)
    with db.batch() as conn:
        raw = json.loads(conn.execute("SELECT totals FROM energy_days").fetchone()[0])
        first = dict(raw["gaps"][0], seconds = 1, end = T + 1000)
        raw.update(
            gaps = [
                dict(first, extra = "discard"),
                dict(first, reason = "unknown"),
                dict(first, seconds = 7),
                dict(first, start = False),
                dict(first, end = T - 1),
                dict(first, seconds = -1),
                None,
            ],
            gapsTruncated = "discard",
        )
        conn.execute("UPDATE energy_days SET totals=?", (json.dumps(raw),))
        conn.execute("UPDATE energy_meters SET history=json_set(history, '$._savedAt', 'bad')")
    loaded = db.load(OWNER)["history"]
    row = loaded["days"][DAY]
    assert "_savedAt" not in loaded and row["sum"]["missing"] == 3
    assert row["gaps"] == [first] and row["gapsTruncated"] is True
    tick(loaded, point(3000, gpu = None), point(6000))
    assert row["sum"]["missing"] == 6 and len(row["gaps"]) == 2


@pytest.mark.parametrize("bad", [None, [], {PREVIOUS: "bad"}, {PREVIOUS: [False]}])
def test_broken_recovery_diagnostics_cannot_destroy_unsettled_totals(tmp_path, bad):
    db = EnergyStore(tmp_path / "test.db")
    db.save(OWNER, _pending(), 0)
    with db.batch() as conn:
        raw = json.loads(conn.execute("SELECT history FROM energy_meters").fetchone()[0])
        raw["_recovery"]["gaps"] = bad
        conn.execute("UPDATE energy_meters SET history=?", (json.dumps(raw),))
    row = db.load(OWNER, recover = True)["history"]["days"][PREVIOUS]
    assert not row.get("gaps") and row["gapsTruncated"] is True
    assert row["sum"]["missing"] == 1 and row["sum"]["seconds"] == 2
