# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Coverage is time with trustworthy inputs, not an estimate of hardware accuracy."""

import json
from datetime import timedelta, timezone

import pytest

from test_energy_host import OWNER as ACCOUNT, setup
from test_energy_math import PLAN, T, UTC, point, request, tick
from test_energy_store import OWNER, _pending
from utils.energy_math import erase, new_book
from utils.energy_store import EnergyStore, validate_import

DAY = "2026-01-02"
PREVIOUS = "2026-01-01"


def coverage(
    measured = 0,
    interpolated = 0,
    missing = 0,
):
    return dict(measured = measured, interpolated = interpolated, missing = missing)


def test_overlapping_interruptions_follow_knots_and_do_not_change_billing():
    book = new_book()
    # CPU misses [1,5], GPU misses [3,6]. The meter estimates [1,6], not 7 seconds.
    before = point(0)
    after = point(
        8000,
        cpuTrace = [(T + x, 100) for x in (0, 1000, 5000, 8000)],
        gpuTrace = [(T + x, 40) for x in (*range(0, 3500, 500), *range(6000, 8500, 500))],
    )
    tick(book, before, after, [request(1200.5, 4900.75), request(4100, 6300.25, 30, "r2")])
    day = book["days"][DAY]
    assert day["sum"]["seconds"] == pytest.approx(8)
    assert day["sum"]["cost"] == pytest.approx(8 * 140 * 10 / 3600000)
    assert day["sum"]["pricedTokens"] == 80
    assert day["quality"] == dict(**coverage(3, 5), cpu = coverage(4, 4), gpu = coverage(5, 3))
    assert sorted(day["interpolations"], key = lambda a: a["start"]) == [
        dict(start = T + 1000, end = T + 5000, source = "cpu", seconds = 4, reason = "cadence"),
        dict(start = T + 3000, end = T + 6000, source = "gpu", seconds = 3, reason = "cadence"),
    ]


def test_fallback_lost_history_and_new_session_excludes_disabled_time():
    book = new_book()
    before = point(0, cpuTrace = [(T - 1, 100), (T, 100)], gpuTrace = [(T - 1, 40), (T, 40)])
    tick(book, before, point(6000), finalize = True)
    tick(book, point(66000), point(69000))
    day = book["days"][DAY]
    assert day["quality"] == dict(**coverage(3, 6), cpu = coverage(3, 6), gpu = coverage(3, 6))
    assert {row["source"] for row in day["interpolations"]} == {"cpu", "gpu"}
    assert all(row["reason"] == "fallback" and row["seconds"] == 6 for row in day["interpolations"])


def test_missing_takes_precedence_globally_but_the_other_sensor_can_be_interpolated():
    book = new_book()
    tick(book, point(0, gpu = None), point(6000, cpuTrace = [(T, 100), (T + 6000, 100)]))
    day = book["days"][DAY]
    assert day["quality"] == dict(
        **coverage(missing = 6), cpu = coverage(interpolated = 6), gpu = coverage(missing = 6)
    )
    assert day["sum"]["missing"] == 6 and day["sum"]["seconds"] == 0
    assert len(day["gaps"]) == len(day["interpolations"]) == 1


@pytest.mark.parametrize("mode,excluded", [("gpu", "cpu"), ("cpu", "gpu")])
def test_mode_switches_count_selected_sensors_only(mode, excluded):
    book = new_book()
    single = dict(PLAN, mode = mode)
    tick(book, point(0), point(3000), plan = single)
    q = book["days"][DAY]["quality"]
    assert q[mode] == coverage(3) and q[excluded] is None
    tick(
        book,
        point(3000),
        point(9000),
        plan = dict(PLAN, mode = excluded),
        edits = [dict(at = T + 5000, before = single)],
    )
    q = book["days"][DAY]["quality"]
    assert q[mode] == coverage(5) and q[excluded] == coverage(4)
    assert q["measured"] == 9


def test_local_midnight_with_monotonic_drift():
    book = new_book()
    offset = -5 * 3600000
    start, stop = offset - 1000, offset + 5000
    tick(
        book,
        point(start),
        dict(point(stop, gpuTrace = [(T + start, 40), (T + stop, 40)]), mono = stop + 600),
        tz = timezone(timedelta(hours = 5)),
    )
    for date, seconds in [(PREVIOUS, 1.1), (DAY, 5.5)]:
        day = book["days"][date]
        assert day["quality"] == dict(
            **coverage(interpolated = seconds),
            cpu = coverage(seconds),
            gpu = coverage(interpolated = seconds),
        )
        assert day["interpolations"][0]["seconds"] == pytest.approx(seconds)
        assert not day.get("gaps")


@pytest.mark.parametrize("clock", [False, True])
def test_pause_or_clock_jump_has_no_interpolation(clock):
    book = new_book()
    tick(book, point(0), dict(point(-20000 if clock else 20000), mono = 20000))
    day = next(iter(book["days"].values()))
    assert day["quality"] == dict(
        **coverage(missing = 20), cpu = coverage(missing = 20), gpu = coverage(missing = 20)
    )
    assert not day.get("interpolations")
    assert day["gaps"][0]["reason"] == ("clock" if clock else "pause")


def test_recovery_adds_only_missing_unsettled_seconds(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    db.save(OWNER, _pending(), 0)
    disk = db.load(OWNER, recover = True)
    q = disk["history"]["days"][PREVIOUS]["quality"]
    assert q == dict(**coverage(2, 0, 1), cpu = coverage(2, 0, 1), gpu = coverage(2, 0, 1))
    db.save(OWNER, disk, 1)
    assert db.load(OWNER, recover = True)["history"]["days"][PREVIOUS]["quality"] == q


def test_truncation_survives_reload_without_affecting_totals_or_deletion(tmp_path):
    book = new_book()
    for i in range(150):
        t = i * 2000
        tick(book, point(t), point(t + 1000, gpuTrace = [(T + t, 40), (T + t + 1000, 40)]))
        # Alternate a missing publication with an intact trace. An absent
        # ring after a sensor has published is itself an estimated interval.
        trace = [(T + t + ms, 40) for ms in (1000, 1500, 2000)]
        tick(book, point(t + 1000), point(t + 2000, gpuTrace = trace))
    db = EnergyStore(tmp_path / "test.db")
    disk = dict(plan = PLAN, history = book, revision = 1, timezone = "UTC")
    assert set(validate_import(disk)["history"]["days"][DAY]) == {"sum", "run", "session"}
    db.save(OWNER, disk, 0)
    saved = db.load(OWNER, recover = True)["history"]
    day = saved["days"][DAY]
    assert day["interpolationTruncated"] and len(day["interpolations"]) == 128
    assert day["interpolations"][0]["start"] == T + 44000
    assert day["quality"] == dict(**coverage(150, 150), cpu = coverage(300), gpu = coverage(150, 150))
    erase(saved, DAY, DAY, T + 300000, UTC)
    assert not saved["days"]


def test_partial_day_after_upgrade_no_private_diagnostics_in_poll(tmp_path):
    hw, _, service, reopen = setup(tmp_path, T)
    hw.step()
    service.tick()
    with service.store.batch() as conn:
        raw = json.loads(conn.execute("SELECT totals FROM energy_days").fetchone()[0])
        raw.pop("quality", None)
        conn.execute("UPDATE energy_days SET totals=?", (json.dumps(raw),))
    svc = reopen()
    assert not svc.gaps(ACCOUNT, DAY, 1).get("quality")
    svc.tick()
    hw.step()
    svc.tick()
    view = svc.view(ACCOUNT)
    assert "quality" not in str(view["history"])
    report = svc.gaps(ACCOUNT, DAY, 1)
    assert report["measured"] == 6
    q = report["quality"]
    assert q["partial"] and q["measured"] == 3
    q["cpu"]["measured"] = 0
    assert svc.gaps(ACCOUNT, DAY, 1)["quality"]["cpu"]["measured"] == 3
    with pytest.raises(PermissionError):
        svc.gaps(("x", "Alice"), DAY, 1)


@pytest.mark.parametrize("cut", [5000, 20000])
def test_pause_tracks_selected_sources_before_and_after_schedule_edit(cut):
    book = new_book()
    tick(
        book,
        point(0),
        point(20000),
        plan = dict(PLAN, mode = "cpu"),
        edits = [dict(at = T + cut, before = dict(PLAN, mode = "gpu"))],
    )
    q = book["days"][DAY]["quality"]
    assert q["missing"] == 20
    assert q["gpu"] == coverage(missing = cut / 1000)
    assert q["cpu"] == (coverage(missing = 20 - cut / 1000) if cut < 20000 else None)


@pytest.mark.parametrize("interrupted", [False, True])
def test_pending_meter_change_is_applied_only_after_its_boundary(tmp_path, interrupted):
    db = EnergyStore(tmp_path / "test.db")
    book = new_book()
    before = dict(PLAN, mode = "cpu")
    after = dict(PLAN, mode = "gpu")
    cached = point(3000, stamp = 2000)
    tick(book, point(0), cached, plan = after, edits = [dict(at = T + 3000, before = before)])
    if interrupted:
        db.save(OWNER, dict(plan = after, history = book, revision = 1, timezone = "UTC"), 0)
        book = db.load(OWNER, recover = True)["history"]
    else:
        tick(book, cached, point(23000), plan = after)
    q = book["days"][DAY]["quality"]
    assert q["cpu"] == coverage(2, 0, 1)
    assert q["gpu"] == (None if interrupted else coverage(missing = 20))
    assert q["missing"] == (1 if interrupted else 21)


def test_damaged_optional_fields_preserve_charges_and_ignore_untrusted_data(tmp_path):
    db = EnergyStore(tmp_path / "test.db")
    book = new_book()
    tick(book, point(0), point(4000, gpuTrace = [(T, 40), (T + 4000, 40)]))
    db.save(OWNER, dict(plan = PLAN, history = book, revision = 1, timezone = "UTC"), 0)
    with db.batch() as conn:
        original = json.loads(conn.execute("SELECT totals FROM energy_days").fetchone()[0])
        event = original["interpolations"][0]
        events = [
            dict(event, reason = "sensitive"),
            dict(event, source = []),
            dict(event, seconds = 99),
            dict(event, seconds = None),
            dict(event, other = "sensitive"),
        ]
        conn.execute(
            "UPDATE energy_days SET totals=?", (json.dumps(dict(original, interpolations = events)),)
        )
    day = db.load(OWNER)["history"]["days"][DAY]
    assert day["interpolationTruncated"] and day["interpolations"] == [event]
    assert day["sum"] == original["sum"] and day["quality"] == original["quality"]
    with db.batch() as conn:
        original["quality"]["gpu"]["measured"] = float("inf")
        conn.execute("UPDATE energy_days SET totals=?", (json.dumps(original),))
    day = db.load(OWNER)["history"]["days"][DAY]
    assert day["sum"] == original["sum"] and "quality" not in day and "interpolations" not in day


def test_pricing_bursts_do_not_fragment_or_multiply_sensor_windows():
    book = new_book()
    requests = [request(i + 0.125, 2000 + i + 0.875, 1, str(i)) for i in range(1000)]
    tick(
        book,
        point(0),
        point(6000, gpuTrace = [(T, 40), (T + 6000, 40)], cpuTrace = [(T, 100), (T + 6000, 100)]),
        requests,
    )
    day = book["days"][DAY]
    assert day["sum"]["tokens"] == 1000
    assert day["quality"] == dict(**coverage(0, 6), cpu = coverage(0, 6), gpu = coverage(0, 6))
    assert len(day["interpolations"]) == 2
    assert all(r["seconds"] == 6 for r in day["interpolations"])


def test_clean_restarts_and_resume_preserve_the_same_day_without_counting_disabled_time(tmp_path):
    hw, _, service, reopen = setup(tmp_path, T)
    for count in range(1, 4):
        hw.step()
        service.tick()
        assert service.gaps(ACCOUNT, DAY, 1)["quality"]["measured"] == count * 3
        service = reopen()
        service.tick()
        assert service.gaps(ACCOUNT, DAY, 1)["quality"]["measured"] == count * 3
    plan = service.view(ACCOUNT)["plan"]
    service.configure(ACCOUNT, dict(plan, enabled = False), "UTC", 1)
    hw.step(60000)
    service.configure(ACCOUNT, plan, "UTC", 2)
    hw.step()
    service.tick()
    assert reopen().gaps(ACCOUNT, DAY, 3)["quality"] == dict(
        **coverage(12), cpu = coverage(12), gpu = coverage(12)
    )


def test_estimated_cross_midnight_quote_does_not_invent_an_interruption_today(tmp_path):
    _, _, service, _ = setup(tmp_path, T)
    meter = next(iter(service.meters.values()))
    book = new_book()
    trace = [(T + i, 40) for i in range(-1500, 1501, 100) if not -1200 < i < -400]
    tick(book, point(-1500), point(1500, gpuTrace = trace), [request(-700, 500)])
    meter.disk["history"] = book
    assert not book["days"][DAY]["sum"].get("estimated")
    assert book["days"][DAY]["sum"]["genEstimated"] == 1
    assert service.gaps(ACCOUNT, PREVIOUS, 1)["estimated"]
    report = service.gaps(ACCOUNT, DAY, 1)
    assert report["quality"]["measured"] == 1.5
    assert not report["interpolations"]
    assert not report["estimated"]


@pytest.mark.parametrize("broken", [None, False, [], {"2026-01-01": [3, 3]}])
def test_recovery_with_unknown_sensor_selection_preserves_billed_totals(tmp_path, broken):
    db = EnergyStore(tmp_path / "test.db")
    db.save(OWNER, _pending(), 0)
    with db.batch() as conn:
        raw = json.loads(conn.execute("SELECT history FROM energy_meters").fetchone()[0])
        raw["_recovery"]["inputs"] = broken
        conn.execute("UPDATE energy_meters SET history=?", (json.dumps(raw),))
    day = db.load(OWNER, recover = True)["history"]["days"][PREVIOUS]
    assert day["sum"]["seconds"] == 2 and day["sum"]["missing"] == 1
    assert day["quality"]["partial"]
    assert day["quality"]["missing"] == 0
