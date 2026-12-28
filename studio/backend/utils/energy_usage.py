# SPDX-License-Identifier: AGPL-3.0-only
"""Owner-only request totals. Only daily counts by immutable account ID reach disk."""

from collections import defaultdict
from datetime import datetime, timedelta

from utils.energy_math import _dated_rows, _day, _deleted


def _add(amounts, account, tokens, seconds):
    pair = amounts.setdefault(account, [0, 0.0])
    pair[0] += tokens
    pair[1] = max(0.0, pair[1] + seconds)


def _daily(left, right, tz):
    while left < right:
        local = datetime.fromtimestamp(left // 1000, tz)
        midnight = (local + timedelta(days = 1)).replace(hour = 0, minute = 0, second = 0, microsecond = 0)
        end = min(right, int(midnight.timestamp() * 1000))
        if end <= left:
            end = right
        yield local.date().isoformat(), left, end
        left = end


def _duration(windows, left, right, book, tz):
    """Union concurrent windows for each account independently, splitting at local midnight."""
    grouped = defaultdict(list)
    for account, start, end in windows:
        a = max(start, left)
        b = min(end, right)
        if a < b:
            grouped[account].append((a, b))
    totals = defaultdict(float)
    for account, spans in grouped.items():
        through = left
        for start, end in sorted(spans):
            for day, a, b in _daily(max(start, through), end, tz):
                for first, last, until in book.get("_deleted", ()):
                    if first <= day <= last:
                        a = max(a, until)
                if b > a:
                    totals[day, account] += b - a
            through = max(through, end)
    return totals


def _row(book, day):
    _dated_rows(book, day)
    return book["days"][day]


class HostUsage:
    """Track requests independently of delayed hardware samples and tariff changes."""

    def __init__(self):
        self.cursor = None
        self.future = []
        self.reset(0)

    def reset(self, at):
        self.since = self.floor = at
        self.running = {}
        self.recent = {}

    def observe(self, snapshot, book, point, previous, tz):
        now = point["t"]
        partial = snapshot["partial"] or not snapshot["logging_enabled"] or self.cursor is None
        self.cursor = snapshot["cursor"]
        entries = [*self.future, *snapshot["entries"]]
        self.future = []
        if previous is None:
            self.reset(now)
            # A request can finish between the sensor read and the first cursor read.
            self.future = [
                r
                for r in entries
                if r["finished_at"] is not None and r["finished_at"] * 1000 >= now
            ]
            return
        before = previous["t"]
        if now < before or abs(now - before - (point["mono"] - previous["mono"])) > 1000:
            self.reset(now)
            _row(book, _day(now, tz))["usageIncomplete"] = True
            return
        running, finished = {}, {}
        left = before
        for row in entries:
            key, account = row["id"], row.get("account_id")
            if not account or key in self.recent or key in finished:
                continue
            start = row["started_at"] * 1000
            end = row["finished_at"]
            if end is not None:
                end *= 1000
                if end > now:
                    self.future.append(row)
                    end = None
                elif end < self.since or end < start:
                    partial = True
                    continue
            if start > now:
                continue
            if key not in self.running:
                # Late publication may overlap a window charged on the last poll.
                left = min(left, max(self.floor, start))
                partial |= max(start, self.since) < self.floor
            if end is None:
                running[key] = (account, start, now)
                continue
            left = min(left, max(self.floor, end))
            finished[key] = (account, start, end)
            if not _deleted(book, end, tz, completion = True):
                day = _row(book, _day(end, tz))
                tokens = row["completion_tokens"]
                if tokens is None or row["status"] != "completed":
                    day["usageIncomplete"] = True
                if tokens:
                    _add(day.setdefault("usage", {}), account, tokens, 0)

        # A dropped running row is known only up to the last successful observation.
        for key in self.running.keys() - running.keys() - finished.keys():
            partial = True
            finished[key] = self.running[key]
        if partial:
            for day, a, _ in _daily(before, now, tz):
                if not _deleted(book, a, tz):
                    _row(book, day)["usageIncomplete"] = True

        # In the common case only the new interval needs a sweep. On late callbacks
        # subtract the old union before crediting the corrected one, including overlaps.
        old = {}
        windows = [*finished.values(), *running.values()]
        if left < before:
            old = _duration([*self.recent.values(), *self.running.values()], left, before, book, tz)
            windows.extend(self.recent.values())
        current = _duration(windows, left, now, book, tz)
        for day, account in old.keys() | current.keys():
            delta = current[day, account] - old.get((day, account), 0)
            if delta:
                _add(_row(book, day).setdefault("usage", {}), account, 0, delta / 1000)
        self.running = running
        self.recent.update(finished)
        # Retain no more completions than the monitor's bounded host feed.
        if len(self.recent) > 4096:
            for key in list(self.recent)[:-4096]:
                self.floor = max(self.floor, self.recent.pop(key)[2])


def report(book, today, cache, people):
    if "usage" not in cache:
        past = {}
        incomplete = False
        for day, row in book["days"].items():
            if day != today:
                incomplete |= bool(row.get("usageIncomplete") or row.get("split"))
                for key, values in row.get("usage", {}).items():
                    _add(past, key, *values)
        cache["usage"] = past, incomplete
    past, incomplete = cache["usage"]
    amounts = {key: list(v) for key, v in past.items()}
    current = book["days"].get(today, {})
    for key, values in current.get("usage", {}).items():
        _add(amounts, key, *values)
    result = dict(rows = public_rows(amounts, people))
    if incomplete or current.get("usageIncomplete") or current.get("split"):
        result["incomplete"] = True
    return result


def public_rows(amounts, people):
    """Resolve labels at read time. Never expose an ID or a former account name."""
    rows = []
    retired_tokens = retired_seconds = 0
    for key, (tokens, seconds) in amounts.items():
        if not (tokens or seconds):
            continue
        if key in people:
            rows.append(dict(kind = "user", label = people[key][0], tokens = tokens, seconds = seconds))
        else:
            retired_tokens += tokens
            retired_seconds += seconds
    rows.sort(key = lambda row: row["label"].casefold())
    if retired_tokens or retired_seconds:
        rows.append(dict(kind = "retired", label = "", tokens = retired_tokens, seconds = retired_seconds))
    return rows
