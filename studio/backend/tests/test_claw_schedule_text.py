# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core.claw.schedule_text import (
    ScheduleTextError,
    describe_schedule,
    next_run_ms,
    parse_schedule_text,
    validate_schedule,
)


def ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).astimezone(timezone.utc).timestamp() * 1000)


NOW = ms("2026-12-11T23:41:00+05:30")
KOLKATA = "Asia/Kolkata"
BERLIN = "Europe/Berlin"

WINDOW = {"kind": "hourly", "hours": 2, "between": ["09:00", "17:00"], "days": [1, 2, 3, 4, 5]}
FORTNIGHT = {"every": 2, "start": "2026-12-11"}

ACCEPTED = [
    ("daily 09:00", {"kind": "daily", "time": "09:00"}),
    ("every day at 9", {"kind": "daily", "time": "09:00"}),
    ("every day at 9am", {"kind": "daily", "time": "09:00"}),
    ("Every Day  At 9AM.", {"kind": "daily", "time": "09:00"}),
    ("9:30pm daily", {"kind": "daily", "time": "21:30"}),
    ("at 09h00 daily", {"kind": "daily", "time": "09:00"}),
    ("noon daily", {"kind": "daily", "time": "12:00"}),
    ("daily at 12am", {"kind": "daily", "time": "00:00"}),
    ("every 30m", {"kind": "interval", "minutes": 30}),
    ("every 30 min", {"kind": "interval", "minutes": 30}),
    ("every 30 minutes", {"kind": "interval", "minutes": 30}),
    ("every half hour", {"kind": "interval", "minutes": 30}),
    ("every 5 minutes", {"kind": "interval", "minutes": 5}),
    ("every 2h", {"kind": "hourly", "hours": 2}),
    ("every 2 hours", {"kind": "hourly", "hours": 2}),
    ("every 24 hours", {"kind": "hourly", "hours": 24}),
    ("hourly", {"kind": "hourly", "hours": 1}),
    ("every hour", {"kind": "hourly", "hours": 1}),
    ("every 90m", {"kind": "interval", "minutes": 90}),
    ("every 1h30m", {"kind": "interval", "minutes": 90}),
    ("every 120 minutes", {"kind": "hourly", "hours": 2}),
    ("weekdays 08:30", {"kind": "weekly", "time": "08:30", "days": [1, 2, 3, 4, 5]}),
    ("every weekday at 8:30", {"kind": "weekly", "time": "08:30", "days": [1, 2, 3, 4, 5]}),
    ("weekends 10:00", {"kind": "weekly", "time": "10:00", "days": [6, 7]}),
    ("mon,thu 18:00", {"kind": "weekly", "time": "18:00", "days": [1, 4]}),
    ("monday and thursday at 6pm", {"kind": "weekly", "time": "18:00", "days": [1, 4]}),
    ("every Sunday 7:15 am", {"kind": "weekly", "time": "07:15", "days": [7]}),
    ("weekly mon 09:00", {"kind": "weekly", "time": "09:00", "days": [1]}),
    ("mon-fri 7am", {"kind": "weekly", "time": "07:00", "days": [1, 2, 3, 4, 5]}),
    ("monthly 1 09:00", {"kind": "monthly", "time": "09:00", "day": 1}),
    ("monthly on the 15th at 8:00", {"kind": "monthly", "time": "08:00", "day": 15}),
    ("on the 31st of every month at 23:00", {"kind": "monthly", "time": "23:00", "day": 31}),
    ("once 2026-12-24 18:00", {"kind": "once", "at": "2026-12-24T18:00"}),
    ("2026-12-24 18:00", {"kind": "once", "at": "2026-12-24T18:00"}),
    ("2026-12-24T18:00", {"kind": "once", "at": "2026-12-24T18:00"}),
    ("in 30m", {"kind": "once", "at": "2026-12-12T00:11"}),
    ("in 2 hours", {"kind": "once", "at": "2026-12-12T01:41"}),
    ("tomorrow 09:00", {"kind": "once", "at": "2026-12-12T09:00"}),
    ("today 23:50", {"kind": "once", "at": "2026-12-11T23:50"}),
    ("0 9 * * *", {"kind": "daily", "time": "09:00"}),
    ("*/30 * * * *", {"kind": "interval", "minutes": 30}),
    ("0 */2 * * *", {"kind": "hourly", "hours": 2}),
    ("0 * * * *", {"kind": "hourly", "hours": 1}),
    ("30 8 * * 1-5", {"kind": "weekly", "time": "08:30", "days": [1, 2, 3, 4, 5]}),
    ("0 10 * * 0,6", {"kind": "weekly", "time": "10:00", "days": [6, 7]}),
    ("0 9 1 * *", {"kind": "monthly", "time": "09:00", "day": 1}),
    ("every 2h between 9am and 5pm on weekdays", WINDOW),
    ("every 2 hours on mon-fri between 09:00 and 17:00", WINDOW),
    ("hourly on weekends", {"kind": "hourly", "hours": 1, "days": [6, 7]}),
    (
        "every other week on mon 09:00",
        {"kind": "weekly", "time": "09:00", "days": [1], **FORTNIGHT},
    ),
    ("every 2 days at 9am", {"kind": "daily", "time": "09:00", **FORTNIGHT}),
    ("every month on the 3rd at 09:00", {"kind": "monthly", "time": "09:00", "day": 3}),
    ("daily 09:00 until 2026-12-31", {"kind": "daily", "time": "09:00", "until": "2026-12-31"}),
    ('{"kind": "daily", "time": "07:00"}', {"kind": "daily", "time": "07:00"}),
]


@pytest.mark.parametrize("text,expected", ACCEPTED)
def test_accepted_forms_read_back_from_their_description(text, expected):
    assert parse_schedule_text(text, KOLKATA, NOW) == expected
    assert parse_schedule_text(describe_schedule(expected), KOLKATA, NOW) == expected


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "interval", "minutes": 1439},
        {"kind": "weekly", "time": "18:00", "days": [1, 2, 3, 4, 5, 6, 7]},
        {**WINDOW, "until": "2027-01-31"},
        {"kind": "weekly", "time": "18:00", "days": [1, 4], **FORTNIGHT, "until": "2027-01-31"},
        {"kind": "monthly", "time": "09:00", "day": 31, "every": 3, "start": "2027-01-31"},
    ],
)
def test_describe_round_trips(schedule):
    assert parse_schedule_text(describe_schedule(schedule), KOLKATA, NOW) == schedule


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "interval", "minutes": 4},
        {"kind": "interval", "minutes": True},
        {"kind": "interval", "minutes": 30, "extra": 1},
        {"kind": "hourly", "hours": 25},
        {"kind": "daily", "time": "9:00"},
        {"kind": "every", "minutes": 30},
        None,
    ],
)
def test_bad_json_is_refused(bad):
    with pytest.raises(ScheduleTextError):
        validate_schedule(bad)


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "whenever",
        "daily",
        "daily 25:00",
        "daily 09:00 10:00",
        "weekly 09:00",
        "monthly 09:00",
        "monthly 32 09:00",
        "every 2m",
        "every 25h",
        "once 2020-01-01 09:00",
        "0 9 1 1 *",
        "every 90m between 09:00 and 17:00",
        "every 2h between 17:00 and 09:00",
        "every 2h on payday",
        "every 30m until 2026-12-31",
        "daily 09:00 until 2026-02-31",
        "daily 09:00 from 2026-12-21",
        "{nope",
    ],
)
def test_bad_text_is_refused(bad):
    with pytest.raises(ScheduleTextError):
        parse_schedule_text(bad, KOLKATA, NOW)


@pytest.mark.parametrize("anchor_iso", ["2026-10-25T00:00:00+00:00", "2026-03-29T00:30:00+00:00"])
def test_intervals_are_anchored_elapsed_time_across_dst(anchor_iso):
    schedule = {"kind": "interval", "minutes": 45}
    anchor = ms(anchor_iso)
    assert next_run_ms(schedule, BERLIN, anchor) == anchor + 45 * 60_000
    for late in (0, 44, 45, 170):
        runs = late // 45 + 1
        after = anchor + late * 60_000
        assert next_run_ms(schedule, BERLIN, after, anchor_ms = anchor) == anchor + runs * 45 * 60_000


@pytest.mark.parametrize(
    "text,zone,after,expected",
    [
        ("daily 09:00", BERLIN, "2026-10-24T10:00:00+00:00", "2026-10-25T08:00:00+00:00"),
        ("daily 09:00", BERLIN, "2026-03-28T09:00:00+00:00", "2026-03-29T07:00:00+00:00"),
        ("daily 02:30", BERLIN, "2026-03-28T12:00:00+00:00", "2026-03-29T01:30:00+00:00"),
        ("mon,thu 18:00", KOLKATA, "2026-12-11T23:41:00+05:30", "2026-12-14T18:00:00+05:30"),
        ("monthly 31 09:00", KOLKATA, "2027-01-31T10:00:00+05:30", "2027-02-28T09:00:00+05:30"),
        ("in 2 hours", KOLKATA, "2026-12-11T23:41:00+05:30", "2026-12-12T01:41:00+05:30"),
        ("in 2 hours", KOLKATA, "2026-12-12T02:41:00+05:30", None),
        (
            "every 2h between 9am and 5pm on weekdays",
            KOLKATA,
            "2026-12-11T17:30:00+05:30",
            "2026-12-14T09:00:00+05:30",
        ),
        (
            "every 2 weeks on fri 09:00",
            KOLKATA,
            "2026-12-18T08:00:00+05:30",
            "2026-12-25T09:00:00+05:30",
        ),
        ("daily 09:00 until 2026-12-12", KOLKATA, "2026-12-12T09:00:00+05:30", None),
    ],
)
def test_next_run(text, zone, after, expected):
    schedule = parse_schedule_text(text, zone, NOW)
    assert next_run_ms(schedule, zone, ms(after)) == (expected and ms(expected))
