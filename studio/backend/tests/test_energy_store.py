# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Server energy persistence, tested only against disposable SQLite databases."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from datetime import date, timedelta
from threading import Barrier
import sqlite3

import pytest

from storage import sqlite_gate
from utils.energy_store import (
    Conflict,
    EnergyStore,
    get_timezone,
    validate_import,
    validate_plan,
    validate_timezone,
)

OWNER = ("local", "alice")


def plan():
    return {
        "enabled": True,
        "mode": "both",
        "currency": "RUB",
        "extra": 0.25,
        "efficiency": 95,
        "rates": ["8,46", "", "0"],
        "slots": [
            {"start": "00:00", "zone": 2},
            {"start": "07:00", "zone": 0},
            {"start": "12:00", "zone": 1},
            {"start": "23:00", "zone": 2},
        ],
    }


def summary():
    return {
        "cpu": 0.3,
        "gpu": 0.5,
        "kwh": 0.8,
        "seconds": 300,
        "missing": 17,
        "unpriced": 0,
        "cost": 2.4,
        "tokens": 35,
        "genCost": 1.1,
        "genSeconds": 90,
        "incomplete": False,
        "partialTokens": True,
        "meter": "both/0.25/95",
    }


def disk(days = 1):
    return {
        "plan": plan(),
        "revision": 1,
        "timezone": "UTC",
        "history": {
            "days": {
                (date(2025, 1, 1) + timedelta(days = i)).isoformat(): {
                    "session": "old",
                    "sum": summary(),
                    "run": summary(),
                }
                for i in range(days)
            },
            "generation": summary(),
            "session": "old",
            "last": 1767225600000,
            "start": 1767225510000,
            "end": 1767225600000,
        },
    }


def test_disabled_and_active_scopes_are_separate_and_survive_reopen(tmp_path):
    path = tmp_path / "subdir" / "test.db"
    db = EnergyStore(path)
    assert db.active() == []
    assert db.load(OWNER) is None
    d = disk()
    db.save(OWNER, d, 0)
    for scope in [("local", "bob"), ("other", "alice"), ("other", "a' OR 1 = 1")]:
        assert db.load(scope) is None
        other = disk(0)
        other["plan"]["enabled"] = False
        db.save(scope, other, 0)
        assert db.load(scope) == other
    reopened = EnergyStore(path)
    assert reopened.active() == [OWNER]
    assert reopened.load(OWNER) == d
    d["revision"] = 2
    d["plan"]["enabled"] = False
    reopened.save(OWNER, d, 1)
    assert db.active() == []


def test_cold_archive_untouched_and_stale_clients_cannot_resurrect_history(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    d = disk(1825)
    db.save(OWNER, d, 0, replace_days = True)
    delta = disk()
    delta["history"]["days"]["2025-01-01"]["sum"]["tokens"] = 99
    db.save(OWNER, delta, 1)
    d["history"]["days"].update(delta["history"]["days"])
    assert db.load(OWNER) == d
    delta["revision"] = 2
    db.save(OWNER, delta, 1, replace_days = True)
    with pytest.raises(Conflict):
        db.save(OWNER, d, 1)
    with pytest.raises(Conflict):
        db.save(OWNER, d, 0, replace_days = True)
    assert db.load(OWNER) == delta


def test_concurrent_updates_only_one_revision_wins(tmp_path):
    path = tmp_path / "test.db"
    EnergyStore(path).save(OWNER, disk(), 0)
    barrier = Barrier(2)

    def update(rate):
        db = EnergyStore(path)
        d = db.load(OWNER)
        d["plan"]["rates"][0] = rate
        d["revision"] = 2
        barrier.wait(timeout = 5)
        try:
            db.save(OWNER, d, 1)
        except Conflict:
            return None
        return rate

    with ThreadPoolExecutor(max_workers = 2) as pool:
        winners = list(filter(None, pool.map(update, ["10", "20"])))
    assert winners == [EnergyStore(path).load(OWNER)["plan"]["rates"][0]]


def test_day_write_failure_rolls_back_settings_deletions_and_revision(tmp_path):
    path = tmp_path / "test.db"
    db = EnergyStore(path)
    db.save(OWNER, disk(3), 0)
    with closing(sqlite_gate.connect(path)) as conn:
        conn.execute(
            "CREATE TRIGGER test_quota BEFORE INSERT ON energy_days "
            "BEGIN SELECT RAISE(ABORT, 'out of space'); END"
        )
    d = disk()
    d["revision"] = 2
    d["plan"]["rates"][0] = "22"
    with pytest.raises(sqlite3.IntegrityError, match = "out of space"):
        db.save(OWNER, d, 1, replace_days = True)
    assert db.load(OWNER) == disk(3)


def test_migration_legacy_and_cross_midnight_preserves_priced_totals(tmp_path):
    old = disk(2)
    del old["timezone"]
    imported = validate_import(old)
    assert imported == dict(old, timezone = "local")
    row = imported["history"]["days"]["2025-01-02"]["sum"]
    row.update(
        pricedTokens = 55,
        carriedTokens = 20,
        crossing = {
            "first": "2025-01-01",
            "tokens": 55,
            "carried": 20,
            "cost": 1.1,
            "seconds": 90,
        },
    )
    db = EnergyStore(tmp_path / "test.db")
    db.save(OWNER, validate_import(imported), 0, replace_days = True)
    assert db.load(OWNER) == imported


def test_no_identifiers_or_transient_data_even_on_interrupted_generation(tmp_path):
    d = disk()
    h = d["history"]
    d["cursor"] = d["plan"]["note"] = "not-for-disk"
    d["plan"]["slots"][0]["prompt"] = "not-for-disk"
    h["cursor"] = "not-for-disk"
    h["running"] = h["interrupted"] = ["not-for-disk"]
    h["pending"] = True
    h["generation"]["untrusted"] = "not-for-disk"
    h["days"]["2025-01-01"]["run"]["extra"] = "not-for-disk"
    original = deepcopy(d)
    checked = validate_import(d)
    assert d == original
    assert "not-for-disk" not in repr(checked)
    assert checked["history"]["generation"]["incomplete"]
    h["_runtime"] = object()
    path = tmp_path / "test.db"
    db = EnergyStore(path)
    db.save(OWNER, d, 0)
    assert db.load(OWNER) == checked
    assert b"not-for-disk" not in path.read_bytes()


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "all"},
        {"currency": "rub"},
        {"enabled": 1},
        {"rates": ["x", "", "0"]},
        {"rates": ["8.", "", "0"]},
        {"rates": ["1e5", "", "0"]},
        {"rates": ["1", "2", "3", "4"]},
        {"rates": []},
        {"rates": ["1"] * 1441},
        {"efficiency": 0},
        {"efficiency": 101},
        {"efficiency": True},
        {"extra": 100001},
        {"extra": float("inf")},
        {"extra": -1},
        {"extra": float("nan")},
        {"extra": 10**400},
        {"slots": []},
        {"slots": [{"start": "00:00", "zone": False}], "rates": [""]},
        {"slots": [{"start": "24:00", "zone": 0}], "rates": [""]},
        {"slots": [{"start": "00:01", "zone": 0}], "rates": [""]},
        {"slots": [{"start": "00:00", "zone": 0}] * 2, "rates": [""]},
    ],
)
def test_invalid_tariffs(change):
    with pytest.raises(ValueError):
        validate_plan(dict(plan(), **change))


def test_full_day_with_all_minute_boundaries():
    p = plan()
    p["rates"] = ["0.00000001"] * 1440
    p["slots"] = [{"start": f"{i // 60:02}:{i % 60:02}", "zone": i} for i in range(1440)]
    assert validate_plan(p) == p
    p["slots"][1], p["slots"][2] = p["slots"][2], p["slots"][1]
    with pytest.raises(ValueError):
        validate_plan(p)


@pytest.mark.parametrize("zone", ["", "../UTC", "UTC\x00", "Mars/Olympus", 42, "a" * 300])
def test_bad_timezone(zone):
    with pytest.raises(ValueError):
        validate_timezone(zone)


@pytest.mark.parametrize(
    "field, value",
    [
        ("revision", -1),
        ("revision", 2**53),
        ("history.start", 1767225600001),
        ("history.end", -10),
        ("history.last", True),
        ("history.days", {"2025-02-29": {}}),
        ("history.generation.tokens", 1.5),
        ("history.generation.seconds", float("inf")),
        ("history.generation.cost", float("nan")),
        ("history.generation.cpu", -0.5),
        ("history.generation.incomplete", 0),
        ("history.generation.pricedTokens", 36),
        ("history.generation.carriedTokens", 1),
        ("history.generation.crossing", {}),
        ("history.generation.partialTokens", "true"),
        ("history.generation.meter", "arbitrary prompt"),
        ("history.days.2025-01-01.session", "x" * 500),
        ("history.days.2025-01-01.sum.gpu", 1e308),
    ],
)
def test_bad_import(field, value):
    d = disk()
    owner = d
    *path, key = field.split(".")
    for item in path:
        owner = owner[item]
    owner[key] = value
    with pytest.raises(ValueError):
        validate_import(d)


def test_example_with_evening_peak_and_overnight_rate():
    p = {
        **plan(),
        "rates": ["8.46", "4.61", "6,14"],
        "slots": [
            {"start": "00:00", "zone": 1},
            {"start": "07:00", "zone": 0},
            {"start": "10:00", "zone": 2},
            {"start": "17:00", "zone": 0},
            {"start": "21:00", "zone": 2},
            {"start": "23:00", "zone": 1},
        ],
    }
    assert validate_plan(p) == p
    assert get_timezone("local") is None
    assert get_timezone("UTC").utcoffset(None) == timedelta()
    assert get_timezone("+03:00").utcoffset(None) == timedelta(hours = 3)
    assert get_timezone("-03:30").utcoffset(None) == timedelta(hours = -3, minutes = -30)
    for name in ("+14:01", "-14:30", "03:00", "+15:00", "+00:60"):
        with pytest.raises(ValueError):
            validate_timezone(name)


def test_archive_replacement_erases_only_the_requested_scope(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    others = [("other", "alice"), ("local", "bob")]
    for scope in [OWNER, *others]:
        db.save(scope, disk(3), 0)
    changed = disk(3)
    changed["revision"] += 1
    del changed["history"]["days"]["2025-01-02"]
    db.save(OWNER, changed, 1, replace_days = True)
    assert db.load(OWNER) == changed
    changed["history"]["days"].clear()
    changed["revision"] += 1
    db.save(OWNER, changed, 2, replace_days = True)
    assert db.load(OWNER) == changed
    for other in others:
        assert db.load(other) == disk(3)


@pytest.mark.parametrize("scope", ["ab", (None, "alice"), ("local", ""), ("", "alice")])
def test_bad_scope_is_rejected_before_binding(tmp_path, scope):
    db = EnergyStore(tmp_path / "test.db")
    with pytest.raises(ValueError):
        db.save(scope, disk(), 0)
    with pytest.raises(ValueError):
        db.load(scope)
    assert not db.active()


def test_stale_settings_and_archive_replacement_require_a_new_revision(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    db.save(OWNER, disk(2), 0)
    for field in ("timezone", "plan", "days"):
        d = disk(2)
        if field == "timezone":
            d["timezone"] = "+03:00"
        elif field == "plan":
            d["plan"]["rates"][0] = "2"
        else:
            d["history"]["days"].clear()
        with pytest.raises(Conflict):
            db.save(OWNER, d, 1, replace_days = field == "days")
        assert db.load(OWNER) == disk(2)


def test_range_delete_atomic_with_later_day_correction_and_revision(tmp_path):
    db = EnergyStore(tmp_path / "meter.db")
    other = ("other", OWNER[1])
    for scope in (OWNER, other):
        db.save(scope, disk(3), 0)
    edited = disk(3)
    deleted = ("2025-01-01", "2025-01-02")
    retained = edited["history"]["days"]["2025-01-03"]
    retained["sum"].update(genCost = 0, pricedTokens = 0, partialTokens = True)
    edited["history"]["days"] = {"2025-01-03": retained}
    with pytest.raises(Conflict):
        db.save(OWNER, edited, 1, delete_range = deleted)
    edited["revision"] = 2
    with closing(sqlite_gate.connect(db.path)) as conn:
        conn.execute(
            "CREATE TRIGGER fail_day BEFORE UPDATE ON energy_days "
            "BEGIN SELECT RAISE(ABORT, 'out of space'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        db.save(OWNER, edited, 1, delete_range = deleted)
    assert db.load(OWNER) == disk(3)
    with closing(sqlite_gate.connect(db.path)) as conn:
        conn.execute("DROP TRIGGER fail_day")
    db.save(OWNER, edited, 1, delete_range = deleted)
    assert db.load(OWNER) == edited and db.load(other) == disk(3)


def test_delete_range_rejects_stale_day_payload(tmp_path):
    db = EnergyStore(tmp_path / "meter.db")
    db.save(OWNER, disk(3), 0)
    edited = dict(disk(1), revision = 2)
    with pytest.raises(ValueError):
        db.save(OWNER, edited, 1, delete_range = ("0000-01-01", "2025-01-01"))
    assert db.load(OWNER) == disk(3)
