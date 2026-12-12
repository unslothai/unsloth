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


# Fri 2026-12-11 23:41 in Kolkata, which has no daylight saving time.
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


def test_relative_rounds_up_to_the_minute():
    now = ms("2026-12-11T23:41:30+05:30")
    assert parse_schedule_text("in 30m", KOLKATA, now) == {"kind": "once", "at": "2026-12-12T00:12"}
    assert parse_schedule_text("in 1 day", "UTC", now) == {"kind": "once", "at": "2026-12-12T18:12"}


REJECTED = [
    ("", "empty"),
    ("every 3m", "at least 5 minutes"),
    ("every minute", "at least 5 minutes"),
    ("*/2 * * * *", "at least 5 minutes"),
    ("every 25 hours", "at most 24 hours"),
    ("every day", "needs a time of day"),
    ("daily", "needs a time of day"),
    ("weekdays", "needs a time of day"),
    ("09:00", "needs a repeat"),
    ("weekly 09:00", "needs a weekday"),
    ("monthly 09:00", "one day of the month"),
    ("monthly 32 09:00", "1 to 31"),
    ("13pm daily", "not a valid 12-hour time"),
    ("daily 25:00", "not a valid time"),
    ("daily 9am 10am", "one time of day"),
    ("once 2020-01-01 10:00", "in the past"),
    ("today 08:00", "in the past"),
    ("once 2026-02-30 10:00", "not a valid date"),
    ("once tomorrow", "needs a time of day"),
    ("*/45 * * * *", "no matching schedule"),
    ("0 9 * 1 *", "month field"),
    ("5 */3 * * *", "no matching schedule"),
    ("every 2 days", "Could not read"),
    ("whenever you feel like it", "Could not read"),
    ("{not json", "does not parse"),
]


@pytest.mark.parametrize("text,fragment", REJECTED)
def test_rejections_list_accepted_forms(text, fragment):
    with pytest.raises(ScheduleTextError) as caught:
        parse_schedule_text(text, KOLKATA, NOW)
    message = str(caught.value)
    assert fragment in message
    assert "Accepted schedules:" in message and "every 30m" in message and "0 9 * * *" in message


def test_unknown_timezone():
    with pytest.raises(ScheduleTextError, match = "Unknown time zone"):
        parse_schedule_text("daily 09:00", "Mars/Olympus", NOW)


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


def test_describe_examples():
    assert describe_schedule({"kind": "interval", "minutes": 30}) == "every 30 min"
    assert describe_schedule({"kind": "hourly", "hours": 2}) == "every 2 h"
    assert describe_schedule({"kind": "daily", "time": "09:00"}) == "daily 09:00"
    assert (
        describe_schedule({"kind": "weekly", "time": "18:00", "days": [4, 1]}) == "Mon, Thu 18:00"
    )
    assert (
        describe_schedule({"kind": "monthly", "time": "09:00", "day": 1})
        == "monthly on day 1 at 09:00"
    )
    assert (
        describe_schedule({"kind": "once", "at": "2026-12-24T18:00"}) == "once on 2026-12-24 18:00"
    )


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


# --- next run -------------------------------------------------------------------------------


def test_interval_next_run_is_anchored_elapsed_time():
    schedule = {"kind": "interval", "minutes": 30}
    start = ms("2026-12-12T00:00:00+00:00")
    assert next_run_ms(schedule, KOLKATA, start) == start + 30 * 60_000
    # Anchored: missed occurrences are skipped and cadence stays on the anchor grid.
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
        "2026-10-25T00:00:00+00:00",  # Berlin falls back at 01:00 UTC
        "2026-03-29T00:30:00+00:00",  # Berlin springs forward at 01:00 UTC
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
    # 09:00 CEST is 07:00 UTC; after the fall-back, 09:00 CET is 08:00 UTC.
    assert next_run_ms(daily, BERLIN, ms("2026-10-24T10:00:00+00:00")) == ms(
        "2026-10-25T08:00:00+00:00"
    )
    assert next_run_ms(daily, BERLIN, ms("2026-10-23T10:00:00+00:00")) == ms(
        "2026-10-24T07:00:00+00:00"
    )
    # Spring forward: 09:00 CET is 08:00 UTC, the next day 09:00 CEST is 07:00 UTC.
    assert next_run_ms(daily, BERLIN, ms("2026-03-28T09:00:00+00:00")) == ms(
        "2026-03-29T07:00:00+00:00"
    )
    # A wall time skipped by the gap runs just after it.
    skipped = {"kind": "daily", "time": "02:30"}
    assert next_run_ms(skipped, BERLIN, ms("2026-03-28T12:00:00+00:00")) == ms(
        "2026-03-29T01:30:00+00:00"
    )


def test_daily_in_a_zone_without_dst():
    daily = {"kind": "daily", "time": "09:00"}
    after = ms("2026-12-11T10:00:00+05:30")  # today's run has passed
    assert next_run_ms(daily, KOLKATA, after) == ms("2026-12-12T09:00:00+05:30")
    july = ms("2026-07-01T08:00:00+05:30")
    assert next_run_ms(daily, KOLKATA, july) == ms("2026-07-01T09:00:00+05:30")


def test_weekly_monthly_once_next_run():
    weekly = parse_schedule_text("mon,thu 18:00", KOLKATA, NOW)
    # Fri 23:41 -> Mon 18:00.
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
