# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Account-scoped energy checkpoints and validated browser archive imports."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import tempfile
import uuid
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from datetime import date, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from storage import sqlite_gate
from utils import energy_archives
from utils.energy_math import (
    _MAX_EPISODES,
    _Curve,
    _Cutoffs,
    _credit,
    _dated_rows,
    _gap,
    _lost_time,
    _settle,
    _unpriced,
    empty_sum,
    new_book,
)
from utils.energy_math import _day as _calendar_day

LIVE = "\x01live"
_log = logging.getLogger(__name__)
_MAX_SAFE = 2**53 - 1
_LAST_MS = 253402300799999  # Last millisecond in calendar year 9999.
_TIME = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
_RATE = re.compile(r"(?:[0-9]{1,8}(?:[.,][0-9]{1,8})?)?")
_SESSION = re.compile(r"[A-Za-z0-9_.:+-]{0,96}")
_NUMBER = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_METER = re.compile(rf"(?:\*|\?|(?:cpu|gpu|both)/{_NUMBER}/{_NUMBER})")
_FIELDS = ("cpu", "gpu", "kwh", "seconds", "missing", "unpriced", "cost", "genCost", "genSeconds")


DEFAULT_PLAN = dict(
    currency = "RUB",
    mode = "gpu",
    enabled = False,
    extra = 0,
    efficiency = 100,
    rates = [""],
    slots = [dict(start = "00:00", zone = 0)],
)


class Conflict(Exception):
    """The caller's settings or archive revision is stale."""


def _check(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid electricity settings or history")


def _scope(scope: tuple[str, str]) -> None:
    _check(
        isinstance(scope, tuple)
        and len(scope) == 2
        and all(isinstance(s, str) and s for s in scope)
    )


def _dict(value) -> dict:
    _check(isinstance(value, dict))
    return value


def _boolean(value) -> bool:
    _check(isinstance(value, bool))
    return value


def _text(
    value,
    pattern: re.Pattern,
    limit: int = 96,
) -> str:
    _check(isinstance(value, str) and len(value) <= limit and pattern.fullmatch(value) is not None)
    return value


def _uint(value, limit = _MAX_SAFE) -> int:
    _check(type(value) is int and 0 <= value <= limit)
    return value


def _number(value, limit = 1e30):
    # Bound even very large JSON integers before attempting float conversion.
    _check(type(value) in (float, int) and 0 <= value <= limit and math.isfinite(value))
    return value


def _day(value) -> str:
    _check(
        isinstance(value, str)
        and len(value) == 10
        and date.fromisoformat(value).isoformat() == value
    )
    return value


def get_timezone(name: str) -> tzinfo | None:
    """'local' follows the server's date-specific offset. Other zones are explicit."""
    _check(isinstance(name, str) and 1 <= len(name) <= 128)
    if name == "local":
        return None
    if name == "UTC":
        return timezone.utc
    if re.fullmatch(r"[+-][0-9]{2}:[0-5][0-9]", name):
        minutes = int(name[1:3]) * 60 + int(name[4:])
        _check(minutes <= 14 * 60)
        return timezone(timedelta(minutes = minutes if name[0] == "+" else -minutes))
    _check(re.fullmatch(r"[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)*", name) is not None)
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, OSError) as exc:
        raise ValueError("Unknown electricity timezone") from exc


def validate_timezone(name: str) -> str:
    get_timezone(name)
    return name


def validate_plan(plan: dict) -> dict:
    p = _dict(plan)
    rates, slots = p.get("rates"), p.get("slots")
    _check(isinstance(rates, list) and 1 <= len(rates) <= 1440)
    _check(isinstance(slots, list) and len(rates) <= len(slots) <= 1440)
    _check(p.get("mode") in ("cpu", "gpu", "both"))
    efficiency = _number(p.get("efficiency"), 100)
    _check(efficiency >= 1)
    schedule = []
    used = set()
    for item in slots:
        slot = _dict(item)
        start = _text(slot.get("start"), _TIME, 5)
        zone = _uint(slot.get("zone"), len(rates) - 1)
        # Each range ends exactly where the next begins, the last at 24:00.
        _check(start > schedule[-1]["start"] if schedule else start == "00:00")
        used.add(zone)
        schedule.append({"start": start, "zone": zone})
    _check(len(used) == len(rates))
    return {
        "enabled": _boolean(p.get("enabled")),
        "mode": p["mode"],
        "currency": _text(p.get("currency"), re.compile("[A-Z]{3}"), 3),
        "efficiency": efficiency,
        "extra": _number(p.get("extra"), 100000),
        "rates": [_text(rate, _RATE, 17) for rate in rates],
        "slots": schedule,
    }


def _summary(raw) -> dict:
    row = _dict(raw)
    result = {key: _number(row.get(key)) for key in _FIELDS}
    result["tokens"] = _uint(row.get("tokens"))
    result["incomplete"] = _boolean(row.get("incomplete"))
    for key in ("partialTokens", "estimated"):
        if key in row:
            result[key] = _boolean(row[key])
    if "meter" in row:
        result["meter"] = _text(row["meter"], _METER)
    for key in ("pricedTokens", "carriedTokens"):
        if key in row:
            result[key] = _uint(row[key])
    priced, carried = result.get("pricedTokens", 0), result.get("carriedTokens", 0)
    _check(carried <= priced <= result["tokens"] + carried)
    if "genEstimated" in row:
        result["genEstimated"] = _uint(row["genEstimated"], priced)
    if "crossing" in row:
        crossing = _dict(row["crossing"])
        seconds = _number(crossing.get("seconds"), result["genSeconds"])
        tokens = _uint(crossing.get("tokens"), priced)
        _check(seconds > 0)
        result["crossing"] = {
            "first": _day(crossing.get("first")),
            "seconds": seconds,
            "cost": _number(crossing.get("cost"), result["genCost"]),
            "tokens": tokens,
            "carried": _uint(crossing.get("carried"), min(tokens, carried)),
        }
        if "genEstimated" in crossing:
            result["crossing"]["genEstimated"] = _uint(
                crossing["genEstimated"], min(tokens, result.get("genEstimated", 0))
            )
    return result


def _history(source) -> dict:
    # Whitelist aggregates. Browser cursors, active IDs and sensor buffers never go to SQLite.
    h = _dict(source)
    result = {key: _uint(h.get(key), _LAST_MS) for key in ("last", "start", "end")}
    _check(result["start"] <= result["end"])
    result["generation"] = _summary(h.get("generation"))
    if _boolean(h.get("pending", False)):
        result["generation"]["incomplete"] = True
    if "session" in h:
        result["session"] = _text(h["session"], _SESSION)
    for key in ("paused", "legacy"):
        if key in h:
            result[key] = _boolean(h[key])
    days = _dict(h.get("days"))
    _check(len(days) <= 36600)
    result["days"] = {
        _day(key): {
            "session": _text(_dict(row).get("session"), _SESSION),
            "sum": _summary(row.get("sum")),
            "run": _summary(row.get("run")),
        }
        for key, row in days.items()
    }
    return result


def validate_import(disk: dict) -> dict:
    """Accept the combined browser v1/v2 checkpoint with its current-day delta applied."""
    d = _dict(disk)
    return {
        "plan": validate_plan(d.get("plan")),
        "timezone": validate_timezone(d.get("timezone", "local")),
        "revision": _uint(d.get("revision", 0)),
        "history": _history(d.get("history")),
    }


def _pack(value: dict) -> str:
    return json.dumps(value, allow_nan = False, separators = (",", ":"))


_DIAGNOSTICS = ("gaps", "gapsTruncated", "quality", "interpolations", "interpolationTruncated")


def _details(row):
    # Read-only views must not permanently expand every date the user browses.
    if "_details" not in row:
        return row
    result = row.copy()
    result.update(result.pop("_details")())
    return result


def _private_days(
    original,
    days,
    *,
    live = False,
):
    # Only the internal sampler may supply diagnostics, never a browser import.
    # Preserve old allocations verbatim without interpreting them as request data.
    fields = ("usage", "usageIncomplete", "split", "_damaged", "_knownTotals")
    if live:
        fields += _DIAGNOSTICS
    for day, row in days.items():
        source = _details(original[day]) if live else original[day]
        for field in fields:
            if field in source:
                row[field] = source[field]


def _restore_gaps(
    row,
    entries,
    missing,
    *,
    recovery = False,
):
    """Damaged optional details must not prevent billing or alter its totals."""
    if not isinstance(entries, list) or not entries:
        row["gapsTruncated"] = True
        return
    if len(entries) > _MAX_EPISODES:
        row["gapsTruncated"] = True
    total = 0
    for item in entries[-_MAX_EPISODES:]:
        try:
            gap = _dict(item)
            left = _number(gap.get("start"), _LAST_MS)
            right = _number(gap.get("end"), _LAST_MS)
            seconds = _number(gap.get("seconds"))
            reason = gap.get("reason")
            _check(left < right and seconds > 0)
            _check(reason in ("cpu", "gpu", "both", "pause", "clock", "recovery"))
            _check(total + seconds <= missing or math.isclose(total + seconds, missing))
        except ValueError:
            row["gapsTruncated"] = True
            continue
        total += seconds
        _gap(row, left, right, seconds, "recovery" if recovery else reason)


def _restore_quality(day):
    """Untrusted optional diagnostics must never prevent loading the monetary totals."""
    raw = day.pop("quality", None)
    events = day.pop("interpolations", [])
    truncated = day.pop("interpolationTruncated", False)
    if raw is None:
        return

    def close(a, b):
        # Same absolute tolerance as the report reader, even for long days.
        return abs(a - b) <= 1e-6

    def coverage(data):
        return {
            key: _number(_dict(data).get(key)) for key in ("measured", "interpolated", "missing")
        }

    try:
        quality = coverage(raw)
        counted = quality["measured"] + quality["interpolated"]
        lost = quality["missing"]
        seconds, missing = day["sum"]["seconds"], day["sum"]["missing"]
        _check(counted + lost > 0)
        _check(counted <= seconds or close(counted, seconds))
        _check(lost <= missing or close(lost, missing))
        if not (close(counted, seconds) and close(lost, missing)):
            quality["partial"] = True
        total = 0
        for name in ("cpu", "gpu"):
            sensor = quality[name] = None if raw.get(name) is None else coverage(raw[name])
            if sensor:
                duration = sum(sensor.values())
                _check(
                    duration > 0 and (duration <= counted + lost or close(duration, counted + lost))
                )
                _check(sensor["missing"] <= lost or close(sensor["missing"], lost))
                total += duration
        _check(total >= counted + lost or close(total, counted + lost))
    except ValueError:
        return
    day["quality"] = quality
    if truncated is not False or not isinstance(events, list) or len(events) > _MAX_EPISODES:
        day["interpolationTruncated"] = True
    totals = {"cpu": 0, "gpu": 0}
    for item in events[-_MAX_EPISODES:] if isinstance(events, list) else ():
        try:
            event = _dict(item)
            start = _number(event.get("start"), _LAST_MS)
            end = _number(event.get("end"), _LAST_MS)
            seconds = _number(event.get("seconds"))
            source = event.get("source")
            reason = event.get("reason")
            _check(start < end and seconds > 0 and source in ("cpu", "gpu"))
            _check(reason in ("cadence", "fallback") and quality[source] is not None)
            limit = quality[source]["interpolated"]
            _check(
                totals[source] + seconds <= limit or math.isclose(totals[source] + seconds, limit)
            )
        except ValueError:
            day["interpolationTruncated"] = True
            continue
        totals[source] += seconds
        day.setdefault("interpolations", []).append(
            dict(start = start, end = end, seconds = seconds, source = source, reason = reason)
        )
    for source, seconds in totals.items():
        if quality[source] and not math.isclose(seconds, quality[source]["interpolated"]):
            day["interpolationTruncated"] = True


def _checkpoint(source, checked, delete_range):
    """Keep the unresolved time and totals if the writer dies before sensors catch up."""
    h = checked["history"]
    tail = source.get("_tail", {})
    left = h["last"]
    right = tail.get("at", left)
    future = source.get("_future", ())
    usage = source.get("_host_pending", {})
    # Non-billed diagnostics can lag without any missing metered time.
    if right <= left and not future and not usage:
        return
    tz = get_timezone(checked["timezone"])
    # Use the normal request grouping and monotonic weights on a scratch book.
    # Empty curves make every unsettled interval unpriced. Never mutate the
    # live book or persist request IDs, sensor buffers or the API cursor.
    book = dict(source, days = {}, generation = dict(h["generation"]), _dirty = set())
    book.setdefault("session", "")
    if delete_range:
        # A completion can follow the cutoff on the very date being cleared.
        # Apply the cutoff to events, not to the aggregate date afterwards.
        book["_deleted"] = [*book.get("_deleted", ()), (*delete_range, right)]
    cutoffs = _Cutoffs(book)
    # A callback between the sample and cursor read may bridge several other
    # requests. Include the overlap now, but credit its tokens only once below.
    later = []
    for row in future:
        completed = row["finished_at"] * 1000
        end = row.get("projectedEnd", completed)
        if end > right and not cutoffs.deleted(completed, tz, row.get("finished_monotonic")):
            later.append(
                dict(
                    id = row["id"],
                    start = row.get("projectedStart", row["started_at"] * 1000),
                    opened = row["started_at"] * 1000,
                    completed = completed,
                    end = end,
                    tokens = row["completion_tokens"],
                    done = True,
                )
            )
    if right > left:
        events = [
            q
            for q in tail["requests"]
            if q["end"] > left
            and not cutoffs.deleted(q.get("completed", q["end"]), tz, q.get("finished_monotonic"))
        ]
        weights = [(at, scale, True) for at, scale, _ in tail["weights"]]
        _settle(
            book,
            checked["plan"],
            left,
            right,
            _Curve([]),
            _Curve([]),
            events + later,
            tail.get("edits", ()),
            weights,
            tz,
            (),
            tail.get("edges", {}),
        )
    # Never extend the observed time beyond the last poll.
    for q in sorted(later, key = lambda q: q["start"]):
        _unpriced(book, q, tz)
    if not book["days"] and not usage:
        return
    recovery = h["_recovery"] = {
        "through": right,
        "days": {
            day: [row["sum"]["missing"], row["sum"]["tokens"]] for day, row in book["days"].items()
        },
    }
    if usage:
        # A participant may finish between the sensor and cursor reads,
        # even when there is no pending owner request or unsettled energy.
        recovery["usage"] = usage
        for day in usage:
            recovery["days"].setdefault(day, [0, 0])
    # Retain exact unsettled boundaries after deletion and midnight cuts.
    # The aggregates stay compatible with older readers and legacy archives.
    if right > left:
        recovery["gaps"] = {
            day: row["gaps"] for day, row in book["days"].items() if row.get("gaps")
        }
        # A mode edit can leave the old meter waiting for its final reading.
        # Retain only device durations. Never persist plan revisions or traces here.
        recovery["inputs"] = {
            day: [(row["quality"][name] or {}).get("missing", 0) for name in ("cpu", "gpu")]
            for day, row in book["days"].items()
            if row.get("quality")
        }
    if any(book[key] != h[key] for key in ("start", "end", "generation")):
        recovery.update(
            start = book["start"], end = book["end"], generation = _summary(book["generation"])
        )


def _recover_inputs(row, seconds, raw):
    # Old checkpoints contain no attribution. Do not assign their unsettled
    # tail to whatever mode happens to be selected after a settings change.
    try:
        _check(isinstance(raw, list) and len(raw) == 2)
        cpu, gpu = (_number(value) for value in raw)
        _check(max(cpu, gpu) <= seconds or math.isclose(max(cpu, gpu), seconds))
        _check(cpu + gpu >= seconds or math.isclose(cpu + gpu, seconds))
    except ValueError:
        if "quality" in row:
            row["quality"]["partial"] = True
        return
    for mode, duration in (
        ("cpu", seconds - gpu),
        ("gpu", seconds - cpu),
        ("both", cpu + gpu - seconds),
    ):
        if duration > 0:
            _lost_time(row, mode, duration)


def _restore_usage(row):
    """Keep valid accounts and energy when one private daily pair is unreadable."""
    if type(row.get("usageIncomplete", False)) is not bool:
        row["usageIncomplete"] = True
    counts = row.get("usage", {})
    if not isinstance(counts, dict):
        row.pop("usage", None)
        row["usageIncomplete"] = True
        return
    invalid = []
    for account, amounts in counts.items():
        try:
            _check(
                isinstance(account, str)
                and account
                and isinstance(amounts, list)
                and len(amounts) == 2
            )
            _uint(amounts[0])
            _number(amounts[1])
        except ValueError:
            invalid.append(account)
    if invalid:
        for account in invalid:
            del counts[account]
        row["usageIncomplete"] = True


def _recover_usage(row, pending):
    """Keep billing available even if a private usage delta is damaged."""
    if not isinstance(pending, dict):
        row["usageIncomplete"] = True
        return
    _restore_usage(pending)
    if pending.get("usageIncomplete"):
        row["usageIncomplete"] = True
    for account, (tokens, seconds) in pending.get("usage", {}).items():
        pair = row.setdefault("usage", {}).setdefault(account, [0, 0.0])
        if tokens + pair[0] > _MAX_SAFE or seconds + pair[1] > 1e30:
            row["usageIncomplete"] = True
            continue
        pair[0] += tokens
        pair[1] += seconds


def _validate_recovery(history, recovery):
    """Validate the entire delta before adding even the first day's values."""
    _check(_uint(_dict(recovery).get("through"), _LAST_MS) >= history["last"])
    days = _dict(recovery.get("days"))
    _check(0 < len(days) <= 36600)
    for day, pair in days.items():
        existing = history["days"].get(_day(day), {})
        _check(isinstance(pair, list) and len(pair) == 2)
        seconds, tokens = _number(pair[0]), _uint(pair[1])
        for field in ("sum", "run"):
            total = existing.get(field, {})
            _uint(tokens + total.get("tokens", 0))
            _number(seconds + total.get("missing", 0))
    if "generation" in recovery:
        _check(_uint(recovery.get("start"), _LAST_MS) <= _uint(recovery.get("end"), _LAST_MS))
        recovery["generation"] = _summary(recovery["generation"])


def _quarantine_recovery(history, marker, zone):
    # Keep the rejected delta private. Its lifetime follows the date of the
    # checkpoint, including when that was the very first write for this day.
    stamp = history.get("_savedAt", history["last"])
    day = _calendar_day(stamp, get_timezone(zone))
    history.setdefault("session", "")
    history["_dirty"] = set()
    settled = day in history["days"]
    _dated_rows(history, day)
    row = history["days"][day]
    original = {"_recovery": marker}
    if "_damaged" in row:
        original["_damaged"] = row["_damaged"]
    else:
        history.setdefault("_damaged", []).append(day)
        if settled:
            # Only the pending delta failed validation. The saved day itself
            # was present and valid, so its confirmed subtotal can be shown.
            row["_knownTotals"] = True
    row["_damaged"] = json.dumps(original).encode().hex()
    row["usageIncomplete"] = True
    _log.warning("Invalid electricity recovery marker retained for inspection")


def _recover(history, recovery):
    """Merge a delta into the loading writer's copy, never into a live snapshot."""
    history["_dirty"] = set()
    history.setdefault("session", "")
    for day, (seconds, tokens) in recovery["days"].items():
        targets = _dated_rows(history, day)
        usage = recovery.get("usage", {})
        if not isinstance(usage, dict):
            history["days"][day]["usageIncomplete"] = True
        elif day in usage:
            _recover_usage(history["days"][day], usage[day])
        if seconds or tokens or not isinstance(usage, dict) or day not in usage:
            _credit(targets, dict(tokens = tokens), partial = True)
        if seconds:
            inputs = recovery.get("inputs")
            _recover_inputs(
                history["days"][day], seconds, inputs.get(day) if isinstance(inputs, dict) else None
            )
        for s in targets:
            s["missing"] += seconds
        if seconds and "gaps" in recovery:
            details = recovery["gaps"]
            entries = details.get(day) if isinstance(details, dict) else None
            _restore_gaps(history["days"][day], entries, seconds, recovery = True)
    history["last"] = recovery["through"]
    if "generation" in recovery:
        for key in ("start", "end", "generation"):
            history[key] = recovery[key]


def _diagnostics(day):
    _restore_quality(day)
    if not isinstance(day.get("gapsTruncated", False), bool):
        day["gapsTruncated"] = True
    if "gaps" in day:
        _restore_gaps(day, day.pop("gaps"), day["sum"]["missing"])


class EnergyStore:
    """A settings revision, current state and per-day aggregates for each account and subject."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.pending = self.path.with_suffix(".pending")
        self.path.parent.mkdir(parents = True, exist_ok = True, mode = 0o700)
        # New files should be private even with a permissive process umask.
        if not self.path.exists():
            self.path.touch(mode = 0o600, exist_ok = True)
        if os.name != "nt" and self.path.stat().st_mode & 0o077:
            self.path.chmod(0o600)
        with closing(sqlite_gate.connect(self.path)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS energy_meters (
                    account TEXT NOT NULL, subject TEXT NOT NULL,
                    revision INTEGER NOT NULL, enabled INTEGER NOT NULL,
                    timezone TEXT NOT NULL, plan TEXT NOT NULL, history TEXT NOT NULL,
                    PRIMARY KEY (account, subject)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS energy_days (
                    account TEXT NOT NULL, subject TEXT NOT NULL, day TEXT NOT NULL,
                    totals TEXT NOT NULL,
                    PRIMARY KEY (account, subject, day)
                ) WITHOUT ROWID;
                """
                + energy_archives.SCHEMA
            )

    @contextmanager
    def _transaction(self, *, write = False):
        # A snapshot read must see the same revision for settings and all dates.
        # A long wait here would block the shared sampler and its shutdown retry.
        with closing(sqlite_gate.connect(self.path, timeout = 0.5)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn

    def batch(self):
        return self._transaction(write = True)

    def mark_session(
        self,
        entries = None,
        interrupted = False,
    ):
        """Only the lease owner may arm or replace the interrupted-session marker."""
        body = _pack(dict(entries = entries, interrupted = interrupted) if entries else {})
        fd, scratch = tempfile.mkstemp(dir = self.path.parent, prefix = self.pending.name + ".")
        try:
            with os.fdopen(fd, "w", encoding = "utf-8") as out:
                out.write(body)
                out.flush()
                os.fsync(out.fileno())
            os.replace(scratch, self.pending)
        finally:
            Path(scratch).unlink(missing_ok = True)

    def defer(self, failed, saved_at, interrupted):
        """Keep only validated replacement rows. No request IDs, sensor buffers or prompts."""
        entries = []
        for scope, disk, dirty, retiring in failed:
            book = disk["history"]
            rows = {k: book["days"][k] for k in dirty if k in book["days"]}
            history = _history(dict(book, days = rows))
            _checkpoint(book, dict(disk, history = history), None)
            recovery = history.pop("_recovery", None)
            if recovery:
                # A callback between the sensor and cursor reads may belong
                # to a date absent from the dirty set. Start with its prior
                # totals, then settle the same delta as normal SQLite recovery.
                for day in recovery["days"]:
                    if day in book["days"]:
                        rows[day] = book["days"][day]
                history = _history(dict(book, days = rows))
            _private_days(rows, history["days"], live = True)
            if recovery:
                history["days"] = deepcopy(history["days"])
                _recover(history, recovery)
                history.pop("_dirty", None)
            for day in history["days"].values():
                # Recovery can fetch the opaque original directly from SQLite.
                if "_damaged" in day:
                    day["_damaged"] = True
            entries.append(
                dict(
                    scope = scope,
                    revision = disk["revision"] - int(retiring),
                    base = book.get("_commit"),
                    previous = book.get("_savedAt"),
                    retiring = retiring,
                    history = history,
                    savedAt = saved_at,
                )
            )
        self.mark_session(entries, interrupted)

    def recover_session(self):
        """Replay a failed final batch under the writer lease before sampling resumes."""
        try:
            raw = self.pending.read_bytes()
        except FileNotFoundError:
            return False
        try:
            pending = _dict(json.loads(raw))
            if not pending:
                return True
            entries = pending["entries"]
            interrupted = _boolean(pending.get("interrupted", False))
            _check(isinstance(entries, list) and bool(entries))
            with self.batch() as conn:
                for entry in entries:
                    scope = tuple(entry["scope"])
                    _scope(scope)
                    row = conn.execute(
                        "SELECT revision, timezone, CAST(plan AS BLOB), history FROM energy_meters "
                        "WHERE account = ? AND subject = ?",
                        scope,
                    ).fetchone()
                    if not row or row[0] != _uint(entry["revision"]):
                        continue
                    prior = json.loads(row[3])
                    # Check both the settings revision and the last committed sample.
                    # The time alone is insufficient during a clock correction or replay.
                    if (
                        prior.get("_commit") != entry["base"]
                        or prior.get("_savedAt") != entry["previous"]
                    ):
                        continue
                    retiring = _boolean(entry["retiring"])
                    plan = json.loads(row[2])
                    if retiring:
                        plan["enabled"] = False
                    disk = dict(
                        revision = row[0] + int(retiring),
                        timezone = row[1],
                        plan = plan,
                        history = entry["history"],
                    )
                    originals = None
                    for date_key, day in disk["history"]["days"].items():
                        day.pop("_details", None)
                        _restore_usage(day)
                        if "_damaged" in day:
                            # A rejected delta may have no day row yet. Rebuild
                            # it from the verified base only on damaged replay.
                            if originals is None:
                                originals = self.load(scope, recover = True, lazy = True)["history"][
                                    "days"
                                ]
                            day["_damaged"] = originals[date_key]["_damaged"]
                    self.save(
                        scope,
                        disk,
                        row[0],
                        saved_at = entry["savedAt"],
                        commit = uuid.uuid4().hex,
                        connection = conn,
                    )
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            # Keep malformed data for a local diagnostic. Never retry it every launch.
            self.pending.replace(
                self.pending.with_name(self.pending.name + ".invalid-" + uuid.uuid4().hex)
            )
            _log.warning("Invalid final electricity checkpoint retained for inspection")
            return True
        return interrupted

    def open_ledgers(self, people):
        """Leave pre-upgrade days in place. Only copy settings to the ID-based ledger."""
        with self.batch() as db:
            energy_archives.refresh_estimates(db)
            existing = {
                row[0]
                for row in db.execute("SELECT account FROM energy_meters WHERE subject=?", (LIVE,))
            }
            rows = db.execute(
                "SELECT account, subject, revision, timezone, CAST(plan AS BLOB) FROM energy_meters "
                "WHERE subject <> ? ORDER BY revision DESC, subject",
                (LIVE,),
            ).fetchall()
            preferred = {}
            for account, subject, revision, zone, plan in rows:
                try:
                    energy_archives.register_legacy(db, (account, subject))
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                    # Preserve the original for repair. Never hide an SQLite I/O failure.
                    _log.warning("Invalid legacy electricity archive. Original rows retained.")
                    continue
                if account in existing or account not in people:
                    continue
                if account not in preferred or subject == people.get(account, (None,))[0]:
                    preferred[account] = (revision, zone, plan)
            for account, (revision, zone, plan) in preferred.items():
                try:
                    settings = validate_plan(json.loads(plan))
                    validate_timezone(zone)
                except (ValueError, TypeError, OverflowError):
                    _log.warning("Invalid legacy electricity settings. Original rows retained.")
                    continue
                settings["enabled"] &= people[account][1]
                db.execute(
                    "INSERT OR IGNORE INTO energy_meters VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        account,
                        LIVE,
                        revision + 1,
                        settings["enabled"],
                        zone,
                        _pack(settings),
                        _pack(new_book()),
                    ),
                )
            return set(
                db.execute(
                    "SELECT account, subject FROM energy_meters WHERE enabled = 1 AND subject = ?",
                    (LIVE,),
                )
            )

    def archives(self, account):
        with self._transaction() as db:
            return energy_archives.summaries(db, account)

    def archive_page(
        self,
        account,
        *args,
        people = None,
    ):
        from utils.energy_usage import public_rows

        labels = [] if callable(people) else None
        with self._transaction() as db:
            data = energy_archives.page(
                db, account, *args, people = None if labels is not None else people, labels = labels
            )
        if labels:
            # Resolve names once after closing the energy snapshot. Never hold
            # a read transaction while opening the separate user database.
            directory = people()
            for item, usage in labels:
                item["rows"] = public_rows(usage, directory)
        return data

    def prepare_archive_delete(self, account, *args):
        with self._transaction() as db:
            return energy_archives.prepare_delete(db, account, *args)

    def delete_archive(self, account, *args):
        commit = self.prepare_archive_delete(account, *args)
        with self.batch() as db:
            commit(db)

    def active(self) -> list[tuple[str, str]]:
        with self._transaction() as db:
            return db.execute(
                "SELECT account, subject FROM energy_meters AS m WHERE enabled = 1 "
                "AND NOT EXISTS (SELECT 1 FROM energy_archives AS a "
                "WHERE a.account=m.account AND a.legacy_subject=m.subject)"
            ).fetchall()

    @staticmethod
    def _raw_day(db, scope, key):
        result = db.execute(
            "SELECT CAST(totals AS BLOB) FROM energy_days "
            "WHERE account=? AND subject=? AND day=?",
            (*scope, key),
        ).fetchone()
        if result is None:
            raise Conflict("Electricity day is no longer available")
        return result[0]

    def _read_details(self, scope, key, summary):
        with self._transaction() as db:
            day = _dict(json.loads(self._raw_day(db, scope, key)))
        # Never combine diagnostics from a newer replacement with an older
        # cached aggregate. I/O errors likewise propagate before any write.
        if day.get("sum") != summary:
            raise Conflict("Electricity day changed")
        _diagnostics(day)
        return {name: day[name] for name in _DIAGNOSTICS if name in day}

    @staticmethod
    def details(row):
        return _details(row)

    def load(
        self,
        scope: tuple[str, str],
        *,
        recover: bool = False,
        lazy: bool = False,
    ) -> dict | None:
        _scope(scope)
        with self._transaction() as db:
            row = db.execute(
                "SELECT revision, timezone, CAST(plan AS BLOB), history FROM energy_meters "
                "WHERE account = ? AND subject = ?",
                scope,
            ).fetchone()
            if row is None:
                return None
            # Keep large event arrays in SQLite. Retain the same on-disk
            # format for older readers and do not materialize a second list
            # of all serialized days. JSON1 is also used by archive queries.
            projection = (
                "CASE WHEN json_valid(totals) THEN "
                "json_remove(totals,'$.gaps','$.interpolations') ELSE totals END"
                if lazy
                else "totals"
            )
            days = db.execute(
                f"SELECT day, CAST({projection} AS BLOB) FROM energy_days "
                "WHERE account = ? AND subject = ?",
                scope,
            )
            history = json.loads(row[3])
            saved = history.get("_savedAt")
            if type(saved) is not int or not 0 <= saved <= _LAST_MS:
                history.pop("_savedAt", None)
            history["days"] = {}
            history.pop("_damaged", None)
            for key, raw in days:
                day = energy_archives._read_day(
                    raw, lambda: self._raw_day(db, scope, key) if lazy else raw
                )
                _restore_usage(day)
                if "_damaged" in day:
                    history.setdefault("_damaged", []).append(key)
                if lazy and ("quality" in day or day["sum"]["missing"]):
                    for name in _DIAGNOSTICS:
                        day.pop(name, None)
                    day["_details"] = lambda k = key, s = day["sum"]: self._read_details(scope, k, s)
                else:
                    _diagnostics(day)
                history["days"][key] = day
        # A retry starts from the same unmodified base. The next successful
        # save atomically writes the recovered dates and replaces the marker.
        if recover and "_recovery" in history:
            recovery = history.pop("_recovery")
            try:
                _validate_recovery(history, recovery)
            except (ValueError, TypeError, RecursionError, OverflowError):
                _quarantine_recovery(history, recovery, row[1])
            else:
                _recover(history, recovery)
        else:
            history.pop("_recovery", None)
        disk = dict(revision = row[0], timezone = row[1], history = history)
        plan = {}
        try:
            plan = _dict(json.loads(row[2]))
            disk["plan"] = validate_plan(plan)
        except (ValueError, TypeError, OverflowError, RecursionError):
            # Read-only recovery until an explicit repair. Never guess a currency
            # for settled amounts when the original currency cannot be decoded.
            currency = plan.get("currency")
            if not isinstance(currency, str) or not re.fullmatch("[A-Z]{3}", currency):
                currency = "XXX"
            safe = dict(deepcopy(DEFAULT_PLAN), currency = currency)
            try:
                safe = validate_plan(
                    {**plan, **{k: safe[k] for k in ("enabled", "rates", "slots")}}
                )
            except (ValueError, TypeError, OverflowError):
                pass
            disk.update(plan = safe, damagedPlan = True)
        return disk

    def save(
        self,
        scope: tuple[str, str],
        disk: dict,
        expected: int,
        *,
        replace_days: bool = False,
        delete_range: tuple[str, str] | None = None,
        connection = None,
        archive = None,
        saved_at: int | None = None,
        commit: str | None = None,
    ) -> None:
        """Commit a delta, with an optional bounded deletion, or replace the archive on import."""
        _scope(scope)
        _uint(expected)
        if delete_range is not None:
            _check(not replace_days and isinstance(delete_range, tuple) and len(delete_range) == 2)
            first, last = delete_range
            if first != "0000-01-01":
                _day(first)
            _check(first <= _day(last))
        d = validate_import(disk)
        if saved_at is not None:
            d["history"]["_savedAt"] = _uint(saved_at, _LAST_MS)
        if commit is not None:
            d["history"]["_commit"] = _text(commit, _SESSION)
        revision = d["revision"]
        _check(revision > 0)
        rows = d["history"].pop("days")
        # Full replacements are browser imports. Only a live writer can
        # supply private recovery inputs outside the public import schema.
        if not replace_days:
            _checkpoint(disk["history"], d, delete_range)
            _private_days(disk["history"]["days"], rows, live = True)
        if delete_range is not None:
            _check(not any(first <= key <= last for key in rows))
        records = [(*scope, key, _pack(row)) for key, row in rows.items()]
        plan, history = _pack(d["plan"]), _pack(d["history"])
        with self.batch() if connection is None else nullcontext(connection) as db:
            current = db.execute(
                "SELECT revision, timezone, plan = ? FROM energy_meters WHERE account = ? AND subject = ?",
                (plan, *scope),
            ).fetchone()
            if (current[0] if current else 0) != expected or revision < expected:
                raise Conflict("Electricity revision changed")
            # No stale sampler may apply edits or erase an archive as part of a routine tick.
            if (
                current
                and revision == expected
                and (
                    replace_days
                    or delete_range is not None
                    or current[1] != d["timezone"]
                    or not current[2]
                )
            ):
                raise Conflict("Electricity revision did not advance")
            if archive is not None:
                _check(revision > expected and delete_range is None)
                source = (
                    "legacy"
                    if not current
                    else (
                        "currency"
                        if archive["plan"]["currency"] != d["plan"]["currency"]
                        else "zone"
                    )
                )
                energy_archives.archive(db, scope[0], archive, source)
                db.execute("DELETE FROM energy_days WHERE account=? AND subject=?", scope)
            # Erasing dates must not implicitly replace an unreadable tariff.
            # Members can manage their own history but cannot edit the host meter.
            preserve_plan = delete_range is not None and bool(disk.get("damagedPlan"))
            db.execute(
                "INSERT INTO energy_meters VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(account, subject) DO UPDATE SET "
                "revision = excluded.revision, enabled = excluded.enabled, "
                "timezone = excluded.timezone, history = excluded.history, "
                "plan = CASE WHEN ? THEN energy_meters.plan ELSE excluded.plan END",
                (
                    *scope,
                    revision,
                    d["plan"]["enabled"],
                    d["timezone"],
                    plan,
                    history,
                    preserve_plan,
                ),
            )
            if replace_days:
                db.execute("DELETE FROM energy_days WHERE account = ? AND subject = ?", scope)
            elif delete_range is not None:
                db.execute(
                    "DELETE FROM energy_days WHERE account = ? AND subject = ? AND day BETWEEN ? AND ?",
                    (*scope, *delete_range),
                )
            db.executemany(
                "INSERT INTO energy_days VALUES (?, ?, ?, ?) "
                "ON CONFLICT(account, subject, day) DO UPDATE SET totals = excluded.totals "
                "WHERE totals <> excluded.totals",
                records,
            )
