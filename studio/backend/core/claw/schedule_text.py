# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import math
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pydantic import ValidationError

from core.scheduled_tasks.schedule import (
    InvalidSchedule,
    next_run_after,
    parse_schedule,
    resolve_timezone,
)

MIN_INTERVAL_MINUTES = 5
MAX_INTERVAL_MINUTES = 24 * 60

ACCEPTED_FORMS = (
    "Accepted schedules: 'every 30m' or 'every 2h' (5 minutes to 24 hours), 'hourly', "
    "'daily 09:00', 'every day at 9am', 'weekdays 08:30', 'weekends 10:00', 'mon,thu 18:00', "
    "'monthly 1 09:00', 'monthly on the 15th at 8:00', 'once 2026-12-24 18:00', "
    "'tomorrow 09:00', 'in 30m', or 5-field cron such as '0 9 * * *' or '*/30 * * * *'. Hourly ones "
    "take 'between 09:00 and 17:00' and 'on mon,tue'; days, weeks and months take a count, as in "
    "'every 2 weeks on mon 09:00 from 2026-12-21'; repeating ones take 'until 2026-12-31'."
)

_DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_DAYS = {
    "mon": 1, "monday": 1, "mondays": 1,
    "tue": 2, "tues": 2, "tuesday": 2, "tuesdays": 2,
    "wed": 3, "weds": 3, "wednesday": 3, "wednesdays": 3,
    "thu": 4, "thur": 4, "thurs": 4, "thursday": 4, "thursdays": 4,
    "fri": 5, "friday": 5, "fridays": 5,
    "sat": 6, "saturday": 6, "saturdays": 6,
    "sun": 7, "sunday": 7, "sundays": 7,
}  # fmt: skip
_UNIT_MINUTES = {
    "m": 1, "min": 1, "mins": 1, "minute": 1, "minutes": 1,
    "h": 60, "hr": 60, "hrs": 60, "hour": 60, "hours": 60,
    "d": 1440, "day": 1440, "days": 1440,
}  # fmt: skip
_DURATION_PART = re.compile(
    r"(?P<n>\d+(?:\.\d+)?|an?|one|half(?: an)?)?\s*"
    r"(?P<u>minutes|minute|mins|min|m|hours|hour|hrs|hr|h|days|day|d)(?![a-z])"
)
_TIME = re.compile(
    r"(?<![\w:./-])(?P<at>(?:at|@)\s*)?"
    r"(?:(?P<noon>noon|midday)|(?P<midnight>midnight)"
    r"|(?P<h>\d{1,2})(?:(?P<sep>[:h.])(?P<m>\d{2})?)?\s*(?P<ap>[ap]\.?m\.?)?)"
    r"(?![\w:])"
)
_DATE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_ORDINAL = re.compile(r"^(\d{1,2})(?:st|nd|rd|th)?$")
_CRON_FIELD = re.compile(r"^[\d*/,-]+$")
_DAY = r"\d{4}-\d{1,2}-\d{1,2}"
_UNTIL = re.compile(rf",? (?:until|till|ending(?: on)?) ({_DAY})$")
_START = re.compile(rf",? (?:from|starting(?: on)?|start(?:s|ing)?) ({_DAY})$")
_BETWEEN = re.compile(r",? (?:between|from) (.+?) (?:and|to) (.+?)(?= on |$)")
_COUNTED = re.compile(r"^(?:every|each) (other|second|\d+) (day|week|month)s?\b,?")
_HOURLY = re.compile(r"^(hourly|(?:every|each) .+?)(?:,? on (.+)|,? (weekdays|weekends))?$")
_DAY_GROUPS = {
    "weekdays": "mon-fri",
    "weekday": "mon-fri",
    "weekends": "sat,sun",
    "weekend": "sat,sun",
}
_FILLER = {"at", "on", "the", "of", "and", "every", "each", "@"}


class ScheduleTextError(ValueError):
    def __init__(self, reason: str):
        self.reason = reason.rstrip(".")
        super().__init__(f"{self.reason}. {ACCEPTED_FORMS}")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _zone(tz: str):
    try:
        return resolve_timezone(tz)
    except InvalidSchedule as exc:
        raise ScheduleTextError(str(exc)) from None


def _cadence(minutes: int) -> dict:
    if minutes < MIN_INTERVAL_MINUTES:
        raise ScheduleTextError(
            f"Intervals must be at least {MIN_INTERVAL_MINUTES} minutes (got {minutes})"
        )
    if minutes > MAX_INTERVAL_MINUTES:
        raise ScheduleTextError(
            f"Intervals can be at most 24 hours (got {minutes} minutes); use a daily schedule"
        )
    if minutes % 60 == 0:
        return {"kind": "hourly", "hours": minutes // 60}
    return {"kind": "interval", "minutes": minutes}


def _duration_minutes(text: str, allow_days: bool = True) -> Optional[float]:
    text = text.strip()
    total = 0.0
    pos = 0
    found = False
    while pos < len(text):
        match = _DURATION_PART.match(text, pos)
        if not match or match.end() == pos:
            return None
        if not allow_days and match.group("u").startswith("d"):
            return None
        count = match.group("n")
        if count is None or count in ("a", "an", "one"):
            value = 1.0
        elif count.startswith("half"):
            value = 0.5
        else:
            value = float(count)
        total += value * _UNIT_MINUTES[match.group("u")]
        found = True
        pos = match.end()
        separator = re.match(r"\s*(?:,|and)?\s*", text[pos:])
        pos += separator.end() if separator else 0
    return total if found else None


def _clock(match: re.Match) -> Optional[str]:
    if match.group("noon"):
        return "12:00"
    if match.group("midnight"):
        return "00:00"
    sep, ap = match.group("sep"), match.group("ap")
    if not (sep or ap or match.group("at")):
        return None
    hour, minute = int(match.group("h")), int(match.group("m") or 0)
    if sep == "." and match.group("m") is None:
        return None
    if ap:
        if not 1 <= hour <= 12:
            raise ScheduleTextError(f"{match.group(0).strip()} is not a valid 12-hour time")
        hour = hour % 12 + (12 if ap.startswith("p") else 0)
    if hour > 23 or minute > 59:
        raise ScheduleTextError(f"{match.group(0).strip()} is not a valid time of day")
    return f"{hour:02d}:{minute:02d}"


def _extract_time(text: str) -> tuple[Optional[str], str]:
    found: list[tuple[re.Match, str]] = []
    for match in _TIME.finditer(text):
        clock = _clock(match)
        if clock is not None:
            found.append((match, clock))
    if not found:
        return None, text
    if len(found) > 1:
        raise ScheduleTextError("Give one time of day per schedule")
    match, clock = found[0]
    return clock, (text[: match.start()] + " " + text[match.end() :]).strip()


def _local_ms(zone, day, clock: str) -> int:
    hour, minute = (int(p) for p in clock.split(":"))
    moment = datetime(day.year, day.month, day.day, hour, minute, tzinfo = zone)
    return int(moment.astimezone(timezone.utc).timestamp() * 1000)


def _once(zone, day, clock: str, now_ms: int) -> dict:
    at = f"{day.isoformat()}T{clock}"
    if _local_ms(zone, day, clock) <= now_ms:
        raise ScheduleTextError(f"{day.isoformat()} {clock} is already in the past")
    return {"kind": "once", "at": at}


def _parse_days(tokens: list[str]) -> Optional[list[int]]:
    days: set[int] = set()
    for token in tokens:
        if "-" in token:
            start, _, end = token.partition("-")
            if start not in _DAYS or end not in _DAYS:
                return None
            first, last = _DAYS[start], _DAYS[end]
            span = (
                range(first, last + 1) if first <= last else [*range(first, 8), *range(1, last + 1)]
            )
            days.update(span)
        elif token in _DAYS:
            days.add(_DAYS[token])
        else:
            return None
    return sorted(days) or None


def _parse_cron(fields: list[str]) -> dict:
    minute, hour, dom, month, dow = fields

    def number(value: str, low: int, high: int) -> Optional[int]:
        return int(value) if value.isdigit() and low <= int(value) <= high else None

    if month != "*":
        raise ScheduleTextError(
            f"Cron '{' '.join(fields)}' has no matching schedule (month field must be *)"
        )
    step = re.fullmatch(r"\*/(\d+)", minute)
    if step and hour == "*" and dom == "*" and dow == "*":
        every = int(step.group(1))
        if every < 60 and 60 % every == 0:
            return _cadence(every)
    hour_step = re.fullmatch(r"\*/(\d+)", hour)
    if minute == "0" and dom == "*" and dow == "*":
        # Cron hours are hours of the day, so the window: a plain interval counts from the first run.
        day = {"between": ["00:00", "23:59"]}
        if hour == "*":
            return {"kind": "hourly", "hours": 1, **day}
        if hour_step and 1 <= int(hour_step.group(1)) <= 24 and 24 % int(hour_step.group(1)) == 0:
            return {"kind": "hourly", "hours": int(hour_step.group(1)), **day}
    m, h = number(minute, 0, 59), number(hour, 0, 23)
    if m is not None and h is not None:
        clock = f"{h:02d}:{m:02d}"
        if dom == "*" and dow == "*":
            return {"kind": "daily", "time": clock}
        if dom == "*":
            days: set[int] = set()
            for part in dow.split(","):
                bounds = part.split("-")
                if not all(b.isdigit() and 0 <= int(b) <= 7 for b in bounds) or len(bounds) > 2:
                    days = set()
                    break
                low, high = int(bounds[0]), int(bounds[-1])
                if low > high:
                    days = set()
                    break
                days.update(7 if d in (0, 7) else d for d in range(low, high + 1))
            if days:
                return {"kind": "weekly", "time": clock, "days": sorted(days)}
        day = number(dom, 1, 31)
        if day is not None and dow == "*":
            if day > 28:
                raise ScheduleTextError(
                    f"Cron '{' '.join(fields)}' skips the months without a day {day}, which a job cannot. "
                    f"'monthly {day} {clock}' runs on the last day of those months instead"
                )
            return {"kind": "monthly", "time": clock, "day": day}
    raise ScheduleTextError(f"Cron '{' '.join(fields)}' has no matching schedule")


def _cron_fields(text: str) -> Optional[list[str]]:
    fields = text.split(" ")
    cron = len(fields) == 5 and all(_CRON_FIELD.match(f) for f in fields)
    return fields if cron and any("*" in f for f in fields) else None


def _normalize(text: str) -> str:
    text = text.strip().strip("\"'`").lower()
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"(\d{4}-\d{1,2}-\d{1,2})t(?=\d)", r"\1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .!;")


def _full_date(text: str) -> str:
    try:
        return datetime(*(int(part) for part in text.split("-"))).date().isoformat()
    except ValueError:
        raise ScheduleTextError(f"{text} is not a valid date") from None


def _window_time(text: str) -> str:
    clock, rest = _extract_time(text if re.search(r"\D", text) else f"at {text}")
    if clock is None or rest:
        raise ScheduleTextError(f"'{text}' is not a time of day like 09:00")
    return clock


def _extended(s: str, tz: str, zone, now_ms: int) -> Optional[dict]:
    until = _UNTIL.search(s)
    if until:
        schedule = parse_schedule_text(s[: until.start()], tz, now_ms)
        if schedule["kind"] in ("once", "interval"):
            raise ScheduleTextError(
                "An end date goes with an hourly, daily, weekly or monthly repeat"
            )
        return validate_schedule({**schedule, "until": _full_date(until.group(1))})
    start = _START.search(s)
    body = s[: start.start()] if start else s
    counted = _COUNTED.match(body)
    if counted:
        word, unit = counted.groups()
        every = 2 if word in ("other", "second") else int(word)
        name = {"day": "daily", "week": "weekly", "month": "monthly"}[unit]
        schedule = parse_schedule_text(f"{name} {body[counted.end() :].strip()}", tz, now_ms)
        if every == 1:
            if start:
                raise ScheduleTextError(
                    "A start date goes with a count above 1, e.g. 'every 2 weeks on mon 09:00'"
                )
            return schedule
        today = datetime.fromtimestamp(now_ms / 1000, tz = timezone.utc).astimezone(zone).date()
        first = _full_date(start.group(1)) if start else today.isoformat()
        return validate_schedule({**schedule, "every": every, "start": first})
    if start:
        raise ScheduleTextError("A start date goes with a count, e.g. 'every 2 weeks on mon 09:00'")
    window = _BETWEEN.search(s)
    hourly = _HOURLY.match(s[: window.start()] + s[window.end() :] if window else s)
    if not hourly or not (window or hourly.group(2) or hourly.group(3)):
        return None
    cadence, on, group = hourly.groups()
    minutes = 60 if cadence == "hourly" else _duration_minutes(cadence.split(" ", 1)[1], False)
    if minutes is None:
        return None
    if minutes % 60 or not 1 <= minutes // 60 <= 24:
        raise ScheduleTextError("A window or days go with whole hours, e.g. 'every 2h on weekdays'")
    schedule = {"kind": "hourly", "hours": int(minutes // 60)}
    if window:
        schedule["between"] = [_window_time(clock) for clock in window.groups()]
    if on or group:
        named = _DAY_GROUPS.get(on or group, on)
        days = _parse_days([t for t in re.split(r"[\s,;/&+]+", named) if t and t not in _FILLER])
        if not days:
            raise ScheduleTextError(f"'{on}' is not a list of weekdays")
        schedule["days"] = days
    return validate_schedule(schedule)


def parse_schedule_text(
    text: str,
    tz: str,
    now_ms: Optional[int] = None,
) -> dict:
    zone = _zone(tz)
    now_ms = _now_ms() if now_ms is None else now_ms
    raw = (text or "").strip()
    if not raw:
        raise ScheduleTextError("The schedule is empty")
    if raw.startswith("{"):
        try:
            value = json.loads(raw)
        except ValueError:
            raise ScheduleTextError("The schedule looks like JSON but does not parse") from None
        return validate_schedule(value)
    s = _normalize(raw)
    extended = _extended(s, tz, zone, now_ms)
    if extended is not None:
        return extended

    fields = _cron_fields(s)
    if fields:
        return _parse_cron(fields)

    relative = re.fullmatch(r"(?:once )?in (.+)", s)
    if relative:
        minutes = _duration_minutes(relative.group(1))
        if minutes is None or minutes <= 0:
            raise ScheduleTextError(f"'{raw}' is not a delay like 'in 30m' or 'in 2 hours'")
        # Up to the next whole minute, in UTC: local arithmetic forgets which pass of a repeated hour it is in.
        due = math.ceil((now_ms + minutes * 60_000) / 60_000)
        target = datetime.fromtimestamp(due * 60, tz = timezone.utc).astimezone(zone)
        clock = target.strftime("%H:%M")
        if _local_ms(zone, target.date(), clock) != int(target.timestamp() * 1000):
            raise ScheduleTextError(
                f"{clock} comes twice on {target.date().isoformat()}, when the clocks go back, and a job "
                "runs the first time. Give a time of day outside that hour"
            )
        return {"kind": "once", "at": target.strftime("%Y-%m-%dT%H:%M")}

    if s in ("hourly", "every hour", "each hour"):
        return {"kind": "hourly", "hours": 1}
    every = re.fullmatch(r"(?:every|each) (.+)", s)
    if every:
        minutes = _duration_minutes(every.group(1), allow_days = False)
        if minutes is not None:
            if minutes != int(minutes):
                raise ScheduleTextError(f"'{raw}' is not a whole number of minutes")
            return _cadence(int(minutes))

    clock, rest = _extract_time(s)
    tokens = [t for t in re.split(r"[\s,;/&+]+", rest) if t and t not in _FILLER]
    once = tokens[:1] == ["once"]
    if once:
        tokens = tokens[1:]
    local_now = datetime.fromtimestamp(now_ms / 1000, tz = timezone.utc).astimezone(zone)

    if len(tokens) == 1 and (
        _DATE.match(tokens[0]) or tokens[0] in ("today", "tomorrow", "tonight")
    ):
        if clock is None:
            raise ScheduleTextError(f"'{raw}' needs a time of day, e.g. 'once 2026-12-24 18:00'")
        token = tokens[0]
        if token in ("today", "tonight"):
            day = local_now.date()
        elif token == "tomorrow":
            day = local_now.date() + timedelta(days = 1)
        else:
            year, month, dom = (int(p) for p in _DATE.match(token).groups())
            try:
                day = datetime(year, month, dom).date()
            except ValueError:
                raise ScheduleTextError(f"{token} is not a valid date") from None
        return _once(zone, day, clock, now_ms)
    if once:
        raise ScheduleTextError(f"'{raw}' needs a date and time, e.g. 'once 2026-12-24 18:00'")

    kind: Optional[dict] = None
    if tokens in (["daily"], ["day"], ["everyday"], ["days"]):
        kind = {"kind": "daily"}
    elif tokens in (["weekdays"], ["weekday"]):
        kind = {"kind": "weekly", "days": [1, 2, 3, 4, 5]}
    elif tokens in (["weekends"], ["weekend"]):
        kind = {"kind": "weekly", "days": [6, 7]}
    elif tokens and any(t in ("monthly", "month") for t in tokens):
        numbers = [t for t in tokens if t not in ("monthly", "month", "day")]
        if len(numbers) != 1 or not _ORDINAL.match(numbers[0]):
            raise ScheduleTextError(f"'{raw}' needs one day of the month, e.g. 'monthly 1 09:00'")
        day_of_month = int(_ORDINAL.match(numbers[0]).group(1))
        if not 1 <= day_of_month <= 31:
            raise ScheduleTextError(f"Day of month must be 1 to 31 (got {day_of_month})")
        kind = {"kind": "monthly", "day": day_of_month}
    elif tokens:
        day_tokens = [t for t in tokens if t not in ("weekly", "week")]
        days = _parse_days(day_tokens) if day_tokens else None
        if days:
            kind = {"kind": "weekly", "days": days}
        elif tokens in (["weekly"], ["week"]):
            raise ScheduleTextError(f"'{raw}' needs a weekday, e.g. 'weekly mon 09:00'")
    if kind is None:
        if clock is not None and not tokens:
            raise ScheduleTextError(
                f"'{raw}' needs a repeat such as 'daily {clock}' or 'tomorrow {clock}'"
            )
        raise ScheduleTextError(f"Could not read '{raw}' as a schedule")
    if clock is None:
        raise ScheduleTextError(f"'{raw}' needs a time of day, e.g. 'daily 09:00'")
    schedule = {"kind": kind["kind"], "time": clock}
    schedule.update({k: v for k, v in kind.items() if k != "kind"})
    return validate_schedule(schedule)


def validate_schedule(schedule: Any) -> dict:
    if not isinstance(schedule, dict):
        raise ScheduleTextError("A schedule must be a JSON object")
    if schedule.get("kind") == "interval":
        minutes = schedule.get("minutes")
        if (
            set(schedule) != {"kind", "minutes"}
            or isinstance(minutes, bool)
            or not isinstance(minutes, int)
        ):
            raise ScheduleTextError('An interval schedule is {"kind": "interval", "minutes": N}')
        if not MIN_INTERVAL_MINUTES <= minutes <= MAX_INTERVAL_MINUTES:
            raise ScheduleTextError(
                f"Interval minutes must be {MIN_INTERVAL_MINUTES} to {MAX_INTERVAL_MINUTES} (got {minutes})"
            )
        return {"kind": "interval", "minutes": minutes}
    try:
        return parse_schedule(schedule).model_dump()
    except ValidationError as exc:
        errors = exc.errors()
        detail = errors[0].get("msg", "invalid") if errors else "invalid"
        raise ScheduleTextError(
            f"Invalid schedule {json.dumps(schedule, default = str)}: {detail}"
        ) from None


def _describe_days(days: list[int]) -> str:
    days = sorted(set(days))
    if days == [1, 2, 3, 4, 5]:
        return "weekdays"
    if days == [6, 7]:
        return "weekends"
    return ", ".join(_DAY_NAMES[day - 1] for day in days)


def describe_schedule(schedule: dict) -> str:
    kind = schedule.get("kind")
    clock, every = schedule.get("time"), schedule.get("every", 1)
    if kind == "interval":
        hours, rest = divmod(int(schedule["minutes"]), 60)
        text = "every " + " ".join([f"{hours} h"] * bool(hours) + [f"{rest} min"] * bool(rest))
    elif kind == "hourly":
        hours = int(schedule["hours"])
        text = "every hour" if hours == 1 else f"every {hours} h"
        if schedule.get("between"):
            text += " between {} and {}".format(*schedule["between"])
        if schedule.get("days"):
            text += f" on {_describe_days(schedule['days'])}"
    elif kind == "daily":
        text = f"daily {clock}" if every == 1 else f"every {every} days {clock}"
    elif kind == "weekly":
        days = _describe_days(schedule["days"])
        text = f"{days} {clock}" if every == 1 else f"every {every} weeks on {days} {clock}"
    elif kind == "monthly":
        text = "monthly" if every == 1 else f"every {every} months"
        text += f" on day {schedule['day']} at {clock}"
    elif kind == "once":
        return f"once on {schedule['at'].replace('T', ' ')}"
    else:
        return json.dumps(schedule, default = str)
    if schedule.get("start"):
        text += f" from {schedule['start']}"
    return f"{text} until {schedule['until']}" if schedule.get("until") else text


def next_run_ms(
    schedule: dict,
    tz: str,
    after_ms: int,
    anchor_ms: Optional[int] = None,
) -> Optional[int]:
    schedule = validate_schedule(schedule)
    if schedule["kind"] == "interval":
        _zone(tz)
        interval_ms = schedule["minutes"] * 60 * 1000
        if anchor_ms is None:
            return after_ms + interval_ms
        intervals = max(0, (after_ms - anchor_ms) // interval_ms + 1)
        return anchor_ms + intervals * interval_ms
    try:
        return next_run_after(parse_schedule(schedule), tz, after_ms, anchor_ms = anchor_ms)
    except InvalidSchedule as exc:
        raise ScheduleTextError(str(exc)) from None


def first_run_ms(text: Any, schedule: dict, tz: str, now_ms: int) -> Optional[int]:
    """A new job's first run, which its interval then counts from: a cron one starts on its own minutes."""
    if schedule["kind"] == "interval" and isinstance(text, str) and _cron_fields(_normalize(text)):
        now = datetime.fromtimestamp(now_ms / 1000, tz = timezone.utc).astimezone(_zone(tz))
        wait = schedule["minutes"] - now.minute % schedule["minutes"]
        first = now.replace(second = 0, microsecond = 0).astimezone(timezone.utc)
        return int((first + timedelta(minutes = wait)).timestamp() * 1000)
    return next_run_ms(schedule, tz, now_ms)
