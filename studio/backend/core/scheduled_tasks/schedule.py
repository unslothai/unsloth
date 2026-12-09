# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""When a task runs next: elapsed hourly intervals or wall clock in its IANA zone."""

from __future__ import annotations

import calendar
import re
from datetime import date, datetime, time as wall_time, timedelta, timezone
from typing import Annotated, Any, Literal, Optional, Union
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    model_serializer,
    model_validator,
)

_CLOCK = re.compile(r"^([01][0-9]|2[0-3]):([0-5][0-9])$")
_LOCAL_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_LOCAL_MINUTE_FORMAT = "%Y-%m-%dT%H:%M"
_MAX_TIMEZONE_LENGTH = 64


class InvalidSchedule(ValueError):
    """A schedule or time zone that cannot produce a run time."""


def _check_clock(value: str) -> str:
    if not _CLOCK.match(value):
        raise ValueError("time must be HH:MM on a 24-hour clock")
    return value


def _check_local_minute(value: str) -> str:
    try:
        datetime.strptime(value, _LOCAL_MINUTE_FORMAT)
    except ValueError:
        raise ValueError("at must be YYYY-MM-DDTHH:MM") from None
    return value


def _check_local_day(value: str) -> str:
    try:
        if _LOCAL_DAY.fullmatch(value) and 1970 <= date.fromisoformat(value).year <= 2999:
            return value
    except ValueError:
        pass
    raise ValueError("dates must be YYYY-MM-DD from 1970 to 2999")


def _check_weekdays(value: list[int]) -> list[int]:
    if any(day < 1 or day > 7 for day in value):
        raise ValueError("days must be ISO weekdays, 1 (Monday) to 7 (Sunday)")
    return sorted(set(value))


Clock = Annotated[str, AfterValidator(_check_clock)]
LocalMinute = Annotated[str, AfterValidator(_check_local_minute)]
LocalDay = Annotated[str, AfterValidator(_check_local_day)]
# ISO weekdays: 1 is Monday, 7 is Sunday.
Weekdays = Annotated[
    list[int], Field(min_length = 1, max_length = 7), AfterValidator(_check_weekdays)
]


class _Schedule(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    @model_serializer(mode = "wrap")
    def _omit_the_defaults(self, handler: SerializerFunctionWrapHandler):
        # Tuples dump as lists so a stored schedule compares equal to a resubmitted one.
        data = {
            key: list(value) if isinstance(value, tuple) else value
            for key, value in handler(self).items()
            if value is not None
        }
        if data.get("every") == 1:
            del data["every"]
        return {"kind": data.pop("kind"), **data}


class OnceSchedule(_Schedule):
    kind: Literal["once"]
    at: LocalMinute


class HourlySchedule(_Schedule):
    """Every `hours` elapsed, or on the hour grid of a `between` window on the allowed `days`."""

    kind: Literal["hourly"]
    hours: int = Field(strict = True, ge = 1, le = 24)
    # Local clock times in the task's zone, both inclusive: runs at from, from + hours, ... to.
    between: Optional[tuple[Clock, Clock]] = None
    days: Optional[Weekdays] = None
    # Last local day, in the task's zone, a run may happen.
    until: Optional[LocalDay] = None

    @model_validator(mode = "after")
    def _window_runs_forward(self):
        if self.between is not None and not self.between[0] < self.between[1]:
            raise ValueError("between must start before it ends")
        return self


class _Repeating(_Schedule):
    """Daily, weekly or monthly, optionally every `every` days, weeks or months from `start`."""

    time: Clock
    every: int = Field(1, strict = True, ge = 1, le = 99)
    # First local day in the task's zone; present exactly when every is above 1.
    start: Optional[LocalDay] = None
    until: Optional[LocalDay] = None

    @model_validator(mode = "after")
    def _start_goes_with_an_interval(self):
        if (self.every > 1) != (self.start is not None):
            raise ValueError("start goes with every above 1, and only then")
        if self.until is not None and self.start is not None and self.until < self.start:
            raise ValueError("until must not be before start")
        return self


class DailySchedule(_Repeating):
    kind: Literal["daily"]


class WeeklySchedule(_Repeating):
    kind: Literal["weekly"]
    days: Weekdays


class MonthlySchedule(_Repeating):
    kind: Literal["monthly"]
    # A month without this day runs on its last day.
    day: int = Field(ge = 1, le = 31)


Schedule = Annotated[
    Union[OnceSchedule, HourlySchedule, DailySchedule, WeeklySchedule, MonthlySchedule],
    Field(discriminator = "kind"),
]
_SCHEDULE = TypeAdapter(Schedule)


def parse_schedule(value: Any) -> Schedule:
    """A schedule from its JSON form; raises pydantic's ValidationError."""
    return _SCHEDULE.validate_python(value)


def resolve_timezone(name: str) -> ZoneInfo:
    if not name or len(name) > _MAX_TIMEZONE_LENGTH:
        raise InvalidSchedule("Unknown time zone.")
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        raise InvalidSchedule(f"Unknown time zone: {name}") from None


def _utc(day: date, clock: wall_time, zone: ZoneInfo) -> datetime:
    # fold=0 (PEP 495) is what moves a skipped time past the gap and picks the first of a repeated one.
    return datetime.combine(day, clock, tzinfo = zone).astimezone(timezone.utc)


def _next_every(
    schedule: Union[DailySchedule, WeeklySchedule, MonthlySchedule],
    clock: wall_time,
    zone: ZoneInfo,
    after: datetime,
) -> Optional[datetime]:
    """The first run on or after start, then every N days, weeks (Monday-based) or months."""
    if isinstance(schedule, MonthlySchedule):
        matches = lambda d: d.day == min(schedule.day, calendar.monthrange(d.year, d.month)[1])
        unit = lambda d: d.year * 12 + d.month - 1
    elif isinstance(schedule, WeeklySchedule):
        matches = lambda d: d.isoweekday() in schedule.days
        unit = lambda d: (d.toordinal() - d.isoweekday()) // 7
    else:
        matches = lambda d: True
        unit = lambda d: d.toordinal()
    start = date.fromisoformat(schedule.start)
    first = next(d for d in (start + timedelta(days = n) for n in range(32)) if matches(d))
    anchor = unit(first)
    today = max(after.astimezone(zone).date(), first)
    for offset in range(31 * (schedule.every + 1)):
        day = today + timedelta(days = offset)
        if matches(day) and (unit(day) - anchor) % schedule.every == 0:
            candidate = _utc(day, clock, zone)
            if candidate > after:
                return candidate
    return None


def _next_hourly_window(
    schedule: HourlySchedule, zone: ZoneInfo, after: datetime
) -> Optional[datetime]:
    """The first wall-clock slot after `after`: from, from + hours, ... to, on the allowed days."""
    first, last = (
        int(clock[:2]) * 60 + int(clock[3:]) for clock in schedule.between or ("00:00", "23:59")
    )
    days = schedule.days or range(1, 8)
    today = after.astimezone(zone).date()
    # Eight days reach the same weekday a week on, whichever single day is set.
    for offset in range(8):
        day = today + timedelta(days = offset)
        if day.isoweekday() not in days:
            continue
        for minutes in range(first, last + 1, schedule.hours * 60):
            candidate = _utc(day, wall_time(minutes // 60, minutes % 60), zone)
            if candidate > after:
                return candidate
    return None


def _next_after(schedule: Schedule, zone: ZoneInfo, after: datetime) -> Optional[datetime]:
    if isinstance(schedule, OnceSchedule):
        moment = datetime.strptime(schedule.at, _LOCAL_MINUTE_FORMAT)
        candidate = _utc(moment.date(), moment.time(), zone)
        return candidate if candidate > after else None
    if isinstance(schedule, HourlySchedule):
        return _next_hourly_window(schedule, zone, after)
    hour, minute = (int(part) for part in schedule.time.split(":"))
    clock = wall_time(hour, minute)
    if schedule.every > 1:
        return _next_every(schedule, clock, zone, after)
    today = after.astimezone(zone).date()
    if isinstance(schedule, MonthlySchedule):
        year, month = today.year, today.month
        for _ in range(2):
            last_day = calendar.monthrange(year, month)[1]
            candidate = _utc(date(year, month, min(schedule.day, last_day)), clock, zone)
            if candidate > after:
                return candidate
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        return None
    days = set(schedule.days) if isinstance(schedule, WeeklySchedule) else None
    # Eight days reach the same weekday a week on, whichever single day is set.
    for offset in range(8):
        day = today + timedelta(days = offset)
        if days is not None and day.isoweekday() not in days:
            continue
        candidate = _utc(day, clock, zone)
        if candidate > after:
            return candidate
    return None


def next_run_after(
    schedule: Schedule,
    timezone_name: str,
    after_ms: int,
    *,
    anchor_ms: Optional[int] = None,
) -> Optional[int]:
    """First run strictly after after_ms (epoch ms), or None once none is left; hourly starts one
    interval out unless a persisted occurrence (anchor_ms) anchors cadence."""
    zone = resolve_timezone(timezone_name)
    if isinstance(schedule, HourlySchedule) and schedule.between is None and schedule.days is None:
        interval_ms = schedule.hours * 60 * 60 * 1000
        if anchor_ms is None:
            following = after_ms + interval_ms
        else:
            # Keep elapsed intervals through DST and delayed polling; missed runs are skipped.
            intervals = max(0, (after_ms - anchor_ms) // interval_ms + 1)
            following = anchor_ms + intervals * interval_ms
    else:
        after = datetime.fromtimestamp(after_ms / 1000, tz = timezone.utc)
        candidate = _next_after(schedule, zone, after)
        following = None if candidate is None else int(candidate.timestamp() * 1000)
    until = None if isinstance(schedule, OnceSchedule) else schedule.until
    if following is not None and until is not None:
        if datetime.fromtimestamp(following / 1000, tz = zone).date() > date.fromisoformat(until):
            return None
    return following
