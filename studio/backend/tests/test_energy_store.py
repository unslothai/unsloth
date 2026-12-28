# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Server energy persistence, tested only against disposable SQLite databases."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from datetime import date, timedelta, timezone
from threading import Barrier
import sqlite3

import pytest

from storage import sqlite_gate
from utils.energy_math import erase, new_book, record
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


MIDNIGHT = 1767225600000  # 2026-01-01 UTC


def _sample(
    ms,
    cpu_ms = None,
    mono = None,
):
    return dict(
        t = MIDNIGHT + ms,
        cpuStamp = MIDNIGHT + (ms if cpu_ms is None else cpu_ms),
        cpu = 100,
        gpu = 150,
        mono = ms if mono is None else mono,
    )


def _done(start, end, tokens):
    return dict(
        id = f"private-id-{start}",
        start = MIDNIGHT + start,
        end = MIDNIGHT + end,
        tokens = tokens,
        done = True,
    )


def _pending(
    *events,
    mode = "both",
    start = 0,
    stop = 3000,
    stamp = 2000,
    mono = None,
):
    d = disk(0)
    d["plan"].update(mode = mode, rates = ["10"], slots = [dict(start = "00:00", zone = 0)])
    d["history"] = new_book()
    record(
        d["history"],
        d["plan"],
        _sample(start),
        _sample(stop, stamp, mono),
        "old",
        events,
        tz = timezone.utc,
    )
    return d


def test_crash_recovery_marks_only_the_unsettled_part_and_survives_retry(tmp_path):
    path = tmp_path / "test.db"
    db = EnergyStore(path)
    d = _pending(_done(100, 500, 7), _done(2100, 2600, 90), _done(2500, 2800, 10))
    expected = deepcopy(d)
    db.save(OWNER, d, 0)
    assert d == expected
    with closing(sqlite_gate.connect(path)) as conn:
        raw = conn.execute("SELECT history FROM energy_meters").fetchone()[0]
        assert "private-id" not in raw and "requests" not in raw and "cpuTrace" not in raw
    # Ordinary reads must still describe the live writer's settled checkpoint.
    settled = db.load(OWNER)["history"]["days"]["2026-01-01"]["sum"]
    assert settled["tokens"] == 7 and settled["missing"] == 0
    first = EnergyStore(path).load(OWNER, recover = True)
    hist = first["history"]
    assert hist["_dirty"] == {"2026-01-01"}
    assert hist["last"] == MIDNIGHT + 3000
    assert hist["generation"]["incomplete"] and hist["generation"]["tokens"] == 100
    for row in ("sum", "run"):
        s = hist["days"]["2026-01-01"][row]
        assert s["tokens"] == 107 and s["pricedTokens"] == 7
        assert s["seconds"] == 2 and s["missing"] == pytest.approx(1) and s["partialTokens"]
        for field in ("cost", "genCost", "kwh", "cpu", "gpu"):
            assert s[field] == settled[field]
    with closing(sqlite_gate.connect(path)) as conn:
        conn.execute(
            "CREATE TRIGGER quota BEFORE UPDATE ON energy_days "
            "BEGIN SELECT RAISE(ABORT, 'out of space'); END"
        )
        with pytest.raises(sqlite3.IntegrityError):
            db.save(OWNER, first, 1)
        conn.execute("DROP TRIGGER quota")
    assert db.load(OWNER, recover = True) == first
    db.save(OWNER, first, 1)
    hist.pop("_dirty")
    assert EnergyStore(path).load(OWNER, recover = True) == first


def test_settlement_supersedes_the_crash_marker_and_preserves_estimate_flag(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    d = _pending(_done(2100, 2600, 100))
    db.save(OWNER, d, 0)
    record(
        d["history"],
        d["plan"],
        _sample(3000, 2000),
        _sample(6000),
        "old",
        [],
        tz = timezone.utc,
        finalize = True,
    )
    h = d["history"]
    h["generation"]["estimated"] = h["days"]["2026-01-01"]["sum"]["estimated"] = True
    db.save(OWNER, d, 1)
    saved = db.load(OWNER, recover = True)["history"]
    assert "_dirty" not in saved and saved["generation"]["estimated"]
    s = saved["days"]["2026-01-01"]["sum"]
    assert s["estimated"] and s["seconds"] == 6 and s["missing"] == 0
    assert s["pricedTokens"] == s["tokens"] == 100


@pytest.mark.parametrize("deleted", ["2025-12-31", "2026-01-01"])
def test_recovery_respects_midnight_monotonic_scale_and_deleted_dates(tmp_path, deleted):
    db = EnergyStore(tmp_path / "test.db")
    d = _pending(
        _done(-700, -300, 7),
        _done(100, 800, 9),
        start = -2000,
        stop = 1000,
        stamp = -1000,
        mono = 1600,
    )
    db.save(OWNER, d, 0)
    erase(d["history"], deleted, deleted, at = MIDNIGHT + 1000, tz = timezone.utc)
    d["revision"] += 1
    db.save(OWNER, d, 1, delete_range = (deleted, deleted))
    h = db.load(OWNER, recover = True)["history"]
    keep = "2026-01-01" if deleted == "2025-12-31" else "2025-12-31"
    assert set(h["days"]) == h["_dirty"] == {keep}
    s = h["days"][keep]["sum"]
    assert s["tokens"] == (9 if keep == "2026-01-01" else 7)
    assert s["missing"] == pytest.approx(1.2) and s["partialTokens"]
    assert h["generation"]["tokens"] == s["tokens"]


def test_diagnostic_lag_is_not_a_gap_and_post_sample_completion_is_counted(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    d = _pending(_done(2100, 2600, 7), mode = "gpu")
    db.save(OWNER, d, 0)
    assert db.load(OWNER, recover = True) == db.load(OWNER)
    d["history"]["_future"] = [
        dict(
            id = "not-for-disk",
            prompt = "not-for-disk",
            started_at = (MIDNIGHT + 2900) / 1000,
            finished_at = (MIDNIGHT + 3050) / 1000,
            completion_tokens = 20,
        )
    ]
    db.save(OWNER, d, 1)
    h = db.load(OWNER, recover = True)["history"]
    s = h["days"]["2026-01-01"]["sum"]
    assert s["tokens"] == 27 and s["pricedTokens"] == 7 and s["partialTokens"]
    assert s["missing"] == 0 and h["last"] == MIDNIGHT + 3000
    assert h["generation"]["incomplete"] and h["generation"]["tokens"] == 20
    assert b"not-for-disk" not in db.path.read_bytes()


def test_delete_preserves_only_completions_after_the_cutoff(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    d = _pending(_done(2100, 2600, 100))
    db.save(OWNER, d, 0)
    day = "2026-01-01"
    erase(d["history"], day, day, at = MIDNIGHT + 3000, tz = timezone.utc)
    d["revision"] += 1
    d["history"]["_future"] = [
        dict(
            id = str(end),
            started_at = (MIDNIGHT + 2900) / 1000,
            finished_at = (MIDNIGHT + end) / 1000,
            completion_tokens = tokens,
        )
        for end, tokens in [(3000, 17), (3100, 23)]
    ]
    db.save(OWNER, d, 1, delete_range = (day, day))
    assert db.load(OWNER)["history"]["days"] == {}
    h = db.load(OWNER, recover = True)["history"]
    s = h["days"][day]["sum"]
    assert s["tokens"] == 23 and s["partialTokens"]
    assert s["missing"] == s["seconds"] == s["cost"] == 0
    assert h["generation"]["tokens"] == 23


def test_browser_import_cannot_restore_private_checkpoint_data(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    d = _pending(_done(2100, 2600, 100))
    d["history"]["_recovery"] = {"days": {"2026-01-01": [1, 200]}}
    d["history"]["_future"] = [{"id": "not-for-disk"}]
    checked = validate_import(d)
    assert not any(key.startswith("_") for key in checked["history"])
    db.save(OWNER, d, 0, replace_days = True)
    assert db.load(OWNER, recover = True) == checked


def test_recovery_does_not_duplicate_the_settled_part_of_an_overlap(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    d = _pending(_done(100, 1800, 11), _done(1700, 2500, 19))
    db.save(OWNER, d, 0)
    assert db.load(OWNER)["history"]["generation"]["tokens"] == 11
    h = db.load(OWNER, recover = True)["history"]
    s = h["days"]["2026-01-01"]["sum"]
    assert s["tokens"] == h["generation"]["tokens"] == 30
    assert s["pricedTokens"] == 0 and h["generation"]["incomplete"]


def test_completion_after_the_sample_joins_both_sides_of_the_sensor_tail(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    bridge = dict(_done(1400, 3000, 0), done = False)
    d = _pending(_done(100, 1900, 10), bridge, _done(2400, 2800, 4))
    d["history"]["_future"] = [
        dict(
            id = bridge["id"],
            started_at = (MIDNIGHT + 1400) / 1000,
            finished_at = (MIDNIGHT + 3100) / 1000,
            completion_tokens = 7,
        )
    ]
    db.save(OWNER, d, 0)
    h = db.load(OWNER, recover = True)["history"]
    assert h["days"]["2026-01-01"]["sum"]["tokens"] == h["generation"]["tokens"] == 21
    assert h["start"] == MIDNIGHT + 100 and h["end"] == MIDNIGHT + 3100
    assert h["generation"]["missing"] == pytest.approx(1) and h["generation"]["incomplete"]


def test_identical_unpriced_replies_keep_the_latest_dates_after_recovery(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    d = disk(0)
    h = d["history"] = new_book()
    before = dict(_sample(-2000), cpu = None, gpu = None)
    record(h, d["plan"], before, _sample(1000), "old", [_done(-1500, -1000, 7)], tz = timezone.utc)
    record(
        h,
        d["plan"],
        _sample(1000),
        _sample(4000, 2000),
        "old",
        [_done(2500, 3000, 7)],
        tz = timezone.utc,
    )
    db.save(OWNER, d, 0)
    restored = db.load(OWNER, recover = True)["history"]
    assert restored["generation"] == h["generation"]
    assert restored["start"] == MIDNIGHT + 2500 and restored["end"] == MIDNIGHT + 3000
    erase(restored, "2025-12-31", "2025-12-31", tz = timezone.utc)
    assert restored["generation"]["tokens"] == 7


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
        ("history.generation.estimated", 1),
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
