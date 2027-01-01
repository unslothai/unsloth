# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from core.claw.schedule_text import (
    ScheduleTextError,
    describe_schedule,
    first_run_ms,
    next_run_ms,
    parse_schedule_text,
    validate_schedule,
)


def ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).timestamp() * 1000)


NOW = ms("2026-12-11T23:41:00+05:30")
KOLKATA = "Asia/Kolkata"
BERLIN = "Europe/Berlin"

WINDOW = {"kind": "hourly", "hours": 2, "between": ["09:00", "17:00"], "days": [1, 2, 3, 4, 5]}
FORTNIGHT = {"every": 2, "start": "2026-12-11"}


def _at(kind: str, time: str, **fields) -> dict:
    return {"kind": kind, "time": time, **fields}


@pytest.mark.parametrize(
    "text,expected",
    [
        ("every day at 9am", _at("daily", "09:00")),
        ("9:30pm daily", _at("daily", "21:30")),
        ("noon daily", _at("daily", "12:00")),
        ("daily at 12am", _at("daily", "00:00")),
        ("every half hour", {"kind": "interval", "minutes": 30}),
        ("hourly", {"kind": "hourly", "hours": 1}),
        ("every 1h30m", {"kind": "interval", "minutes": 90}),
        ("every 120 minutes", {"kind": "hourly", "hours": 2}),
        ("weekdays 08:30", _at("weekly", "08:30", days = [1, 2, 3, 4, 5])),
        ("weekends 10:00", _at("weekly", "10:00", days = [6, 7])),
        ("monday and thursday at 6pm", _at("weekly", "18:00", days = [1, 4])),
        ("mon-fri 7am", _at("weekly", "07:00", days = [1, 2, 3, 4, 5])),
        ("monthly 1 09:00", _at("monthly", "09:00", day = 1)),
        ("on the 31st of every month at 23:00", _at("monthly", "23:00", day = 31)),
        ("2026-12-24T18:00", {"kind": "once", "at": "2026-12-24T18:00"}),
        ("in 2 hours", {"kind": "once", "at": "2026-12-12T01:41"}),
        ("tomorrow 09:00", {"kind": "once", "at": "2026-12-12T09:00"}),
        ("today 23:50", {"kind": "once", "at": "2026-12-11T23:50"}),
        ("0 9 * * *", _at("daily", "09:00")),
        ("*/30 * * * *", {"kind": "interval", "minutes": 30}),
        ("0 * * * *", {"kind": "hourly", "hours": 1, "between": ["00:00", "23:59"]}),
        ("0 */2 * * *", {"kind": "hourly", "hours": 2, "between": ["00:00", "23:59"]}),
        ("30 8 * * 1-5", _at("weekly", "08:30", days = [1, 2, 3, 4, 5])),
        ("0 9 28 * *", _at("monthly", "09:00", day = 28)),
        ("0 10 * * 0,6", _at("weekly", "10:00", days = [6, 7])),
        ("every 2 hours on mon-fri between 09:00 and 17:00", WINDOW),
        ("every other week on mon 09:00", _at("weekly", "09:00", days = [1], **FORTNIGHT)),
        ("every 1 day at 9am", _at("daily", "09:00")),
        ("every 2 days at 9am", _at("daily", "09:00", **FORTNIGHT)),
        ("daily 09:00 until 2026-12-31", _at("daily", "09:00", until = "2026-12-31")),
        ('{"kind": "daily", "time": "07:00"}', _at("daily", "07:00")),
        (None, {"kind": "interval", "minutes": 1439}),
        (None, _at("weekly", "18:00", days = [1, 4], **FORTNIGHT, until = "2027-01-31")),
        (None, _at("monthly", "09:00", day = 31, every = 3, start = "2027-01-31")),
    ],
)
def test_a_schedule_reads_back_from_its_text_and_its_description(text, expected):
    for form in (text or describe_schedule(expected), describe_schedule(expected)):
        assert parse_schedule_text(form, KOLKATA, NOW) == expected


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "interval", "minutes": 4},
        {"kind": "interval", "minutes": True},
        {"kind": "interval", "minutes": 30, "extra": 1},
        {"kind": "daily", "time": "9:00"},
        None,
        "",
        "whenever",
        "daily 25:00",
        "daily 09:00 10:00",
        "monthly 09:00",
        "monthly 32 09:00",
        "every 2m",
        "once 2020-01-01 09:00",
        "0 9 1 1 *",
        "0 9 29 * *",
        "every 1 day 09:00 from 2026-12-27",
        "every 1 week on mon 09:00 starting 2026-12-27",
        "0 9 31 * *",
        "every 90m between 09:00 and 17:00",
        "every 2h between 17:00 and 09:00",
        "every 30m until 2026-12-31",
        "daily 09:00 until 2026-02-31",
        "{nope",
    ],
)
def test_a_bad_schedule_is_refused(bad):
    with pytest.raises(ScheduleTextError):
        if isinstance(bad, str):
            parse_schedule_text(bad, KOLKATA, NOW)
        else:
            validate_schedule(bad)


@pytest.mark.parametrize("anchor_iso", ["2026-10-25T00:00:00+00:00", "2026-03-29T00:30:00+00:00"])
def test_intervals_are_anchored_elapsed_time_across_dst(anchor_iso):
    schedule = {"kind": "interval", "minutes": 45}
    anchor = ms(anchor_iso)
    assert next_run_ms(schedule, BERLIN, anchor) == anchor + 45 * 60_000
    for late, due in ((44, 45), (45, 90), (170, 180)):
        found = next_run_ms(schedule, BERLIN, anchor + late * 60_000, anchor_ms = anchor)
        assert found == anchor + due * 60_000


@pytest.mark.parametrize(
    "text,zone,after,expected",
    [
        ("daily 09:00", BERLIN, "2026-10-24T10:00+00:00", "2026-10-25T08:00+00:00"),
        ("daily 09:00", BERLIN, "2026-03-28T09:00+00:00", "2026-03-29T07:00+00:00"),
        ("daily 02:30", BERLIN, "2026-03-28T12:00+00:00", "2026-03-29T01:30+00:00"),
        ("mon,thu 18:00", KOLKATA, "2026-12-11T23:41+05:30", "2026-12-14T18:00+05:30"),
        ("monthly 31 09:00", KOLKATA, "2027-01-31T10:00+05:30", "2027-02-28T09:00+05:30"),
        ("in 2 hours", KOLKATA, "2026-12-11T23:41+05:30", "2026-12-12T01:41+05:30"),
        ("in 2 hours", KOLKATA, "2026-12-12T02:41+05:30", None),
        (WINDOW, KOLKATA, "2026-12-11T17:30+05:30", "2026-12-14T09:00+05:30"),
        ("every 2 weeks on fri 09:00", KOLKATA, "2026-12-18T08:00+05:30", "2026-12-25T09:00+05:30"),
        ("daily 09:00 until 2026-12-12", KOLKATA, "2026-12-12T09:00+05:30", None),
    ],
)
def test_next_run(text, zone, after, expected):
    schedule = parse_schedule_text(text, zone, NOW) if isinstance(text, str) else text
    assert next_run_ms(schedule, zone, ms(after)) == (expected and ms(expected))


@pytest.mark.parametrize(
    "text,zone,clocks",
    [
        ("*/30 * * * *", "UTC", ["12:30", "13:00", "13:30"]),
        ("*/20 * * * *", KOLKATA, ["17:40", "18:00", "18:20"]),
        ("0 * * * *", KOLKATA, ["18:00", "19:00", "20:00"]),
        ("0 */3 * * *", "UTC", ["15:00", "18:00", "21:00"]),
        ("every 30m", "UTC", ["12:37", "13:07", "13:37"]),
        ("every 2h", "UTC", ["14:07", "16:07", "18:07"]),
    ],
)
def test_cron_runs_on_the_clock_and_an_interval_from_when_it_was_made(text, zone, clocks):
    now = ms("2026-12-11T12:07:00+00:00")
    schedule = parse_schedule_text(text, zone, now)
    runs = [first_run_ms(text, schedule, zone, now)]
    while len(runs) < len(clocks):
        runs.append(next_run_ms(schedule, zone, runs[-1], anchor_ms = runs[0]))
    local = [datetime.fromtimestamp(run / 1000, tz = ZoneInfo(zone)) for run in runs]
    assert [f"{at:%H:%M}" for at in local] == clocks


@pytest.mark.parametrize(
    "now, text, at",
    [
        ("2026-11-01T00:55-04:00", "in 30m", "2026-11-01T01:25"),
        ("2026-11-01T00:55-04:00", "in 70m", None),
        ("2026-11-01T00:55:30-04:00", "in 70m", None),
        ("2026-11-01T01:50:30.250-04:00", "in 30m", None),
        ("2026-11-01T00:55:30-04:00", "in 30m", "2026-11-01T01:26"),
        ("2026-11-01T00:59:30-04:00", "in 60m", None),
        ("2026-11-01T00:59:30-04:00", "in 120m", "2026-11-01T02:00"),
        ("2026-12-11T12:07:00.001+00:00", "in 30m", "2026-12-11T07:38"),
        ("2026-11-01T01:50-04:00", "in 30m", None),
        ("2026-11-01T01:50-04:00", "in 80m", "2026-11-01T02:10"),
        ("2027-03-14T01:50-05:00", "in 30m", "2027-03-14T03:20"),
    ],
)
def test_a_delay_ends_when_it_says_around_a_clock_change(now, text, at):
    zone = "America/New_York"
    if at is None:
        with pytest.raises(ScheduleTextError, match = "comes twice"):
            parse_schedule_text(text, zone, ms(now))
        return
    schedule = parse_schedule_text(text, zone, ms(now))
    late = next_run_ms(schedule, zone, ms(now)) - ms(now) - int(text[3:-1]) * 60_000
    assert schedule["at"] == at and 0 <= late < 60_000
