# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Schedule strings to schedule JSON, descriptions, and next run times across DST."""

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
    ('{"kind": "daily", "time": "07:00"}', {"kind": "daily", "time": "07:00"}),
]


@pytest.mark.parametrize("text,expected", ACCEPTED)
def test_accepted_forms(text, expected):
    assert parse_schedule_text(text, KOLKATA, NOW) == expected


@pytest.mark.parametrize(
    "schedule",
    [
        {"kind": "interval", "minutes": 30},
        {"kind": "interval", "minutes": 90},
        {"kind": "interval", "minutes": 150},
        {"kind": "interval", "minutes": 1439},
        {"kind": "hourly", "hours": 1},
        {"kind": "hourly", "hours": 6},
        {"kind": "daily", "time": "09:00"},
        {"kind": "weekly", "time": "08:30", "days": [1, 2, 3, 4, 5]},
        {"kind": "weekly", "time": "10:00", "days": [6, 7]},
        {"kind": "weekly", "time": "18:00", "days": [1, 4]},
        {"kind": "weekly", "time": "18:00", "days": [1, 2, 3, 4, 5, 6, 7]},
        {"kind": "monthly", "time": "09:00", "day": 1},
        {"kind": "once", "at": "2026-12-24T18:00"},
    ],
)
def test_describe_round_trips(schedule):
    text = describe_schedule(schedule)
    assert parse_schedule_text(text, KOLKATA, NOW) == schedule


def test_validate_schedule():
    assert validate_schedule({"kind": "weekly", "time": "08:00", "days": [5, 1, 1]}) == {
        "kind": "weekly",
        "time": "08:00",
        "days": [1, 5],
    }
    assert validate_schedule({"kind": "interval", "minutes": 45}) == {
        "kind": "interval",
        "minutes": 45,
    }
    for bad in (
        {"kind": "interval", "minutes": 4},
        {"kind": "interval", "minutes": 1441},
        {"kind": "interval", "minutes": "30"},
        {"kind": "interval", "minutes": True},
        {"kind": "interval", "minutes": 30, "extra": 1},
        {"kind": "hourly", "hours": 25},
        {"kind": "daily", "time": "9:00"},
        {"kind": "every", "minutes": 30},
        "daily 09:00",
        None,
    ):
        with pytest.raises(ScheduleTextError):
            validate_schedule(bad)


def test_interval_next_run_is_anchored_elapsed_time():
    schedule = {"kind": "interval", "minutes": 30}
    start = ms("2026-12-12T00:00:00+00:00")
    assert next_run_ms(schedule, KOLKATA, start) == start + 30 * 60_000
    assert (
        next_run_ms(schedule, KOLKATA, start + 95 * 60_000, anchor_ms = start) == start + 120 * 60_000
    )
    assert (
        next_run_ms(schedule, KOLKATA, start + 120 * 60_000, anchor_ms = start)
        == start + 150 * 60_000
    )


@pytest.mark.parametrize(
    "anchor_iso",
    [
        "2026-10-25T00:00:00+00:00",
        "2026-03-29T00:30:00+00:00",
    ],
)
def test_interval_ignores_berlin_dst(anchor_iso):
    schedule = {"kind": "interval", "minutes": 45}
    anchor = ms(anchor_iso)
    previous = anchor
    for _ in range(8):
        upcoming = next_run_ms(schedule, BERLIN, previous, anchor_ms = anchor)
        assert upcoming - previous == 45 * 60_000
        previous = upcoming


def test_daily_follows_berlin_wall_clock_across_dst():
    daily = {"kind": "daily", "time": "09:00"}
    assert next_run_ms(daily, BERLIN, ms("2026-10-24T10:00:00+00:00")) == ms(
        "2026-10-25T08:00:00+00:00"
    )
    assert next_run_ms(daily, BERLIN, ms("2026-10-23T10:00:00+00:00")) == ms(
        "2026-10-24T07:00:00+00:00"
    )
    assert next_run_ms(daily, BERLIN, ms("2026-03-28T09:00:00+00:00")) == ms(
        "2026-03-29T07:00:00+00:00"
    )
    skipped = {"kind": "daily", "time": "02:30"}
    assert next_run_ms(skipped, BERLIN, ms("2026-03-28T12:00:00+00:00")) == ms(
        "2026-03-29T01:30:00+00:00"
    )


def test_weekly_monthly_once_next_run():
    weekly = parse_schedule_text("mon,thu 18:00", KOLKATA, NOW)
    assert next_run_ms(weekly, KOLKATA, NOW) == ms("2026-12-14T18:00:00+05:30")
    monthly = parse_schedule_text("monthly on the 31st at 09:00", KOLKATA, NOW)
    assert next_run_ms(monthly, KOLKATA, NOW) == ms("2026-12-31T09:00:00+05:30")
    assert next_run_ms(monthly, KOLKATA, ms("2027-01-31T10:00:00+05:30")) == ms(
        "2027-02-28T09:00:00+05:30"
    )
    once = parse_schedule_text("in 2 hours", KOLKATA, NOW)
    assert next_run_ms(once, KOLKATA, NOW) == NOW + 2 * 3600_000
    assert next_run_ms(once, KOLKATA, NOW + 3 * 3600_000) is None
    hourly = parse_schedule_text("every 2h", KOLKATA, NOW)
    assert next_run_ms(hourly, KOLKATA, NOW) == NOW + 2 * 3600_000
