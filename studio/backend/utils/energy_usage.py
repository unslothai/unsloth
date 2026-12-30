# SPDX-License-Identifier: AGPL-3.0-only
"""Owner-only request totals. Only daily counts by immutable account ID reach disk."""

from bisect import bisect_right
from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime, timedelta
from operator import itemgetter

from utils.energy_math import _Cutoffs, _dated_rows, _day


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


def _convert(clock, at, axis):
    """Translate a calendar/monotonic boundary, including late corrections."""
    last = clock[-1]
    if at >= last[axis]:
        return last[1 - axis] + (at - last[axis])
    i = bisect_right(clock, at, key = itemgetter(axis))
    a = clock[max(0, i - 1)]
    if not i:
        return a[1 - axis] + (at - a[axis])
    b = clock[i]
    fraction = (at - a[axis]) / (b[axis] - a[axis])
    return a[1 - axis] + fraction * (b[1 - axis] - a[1 - axis])


def _window(row, clock):
    # Only the in-process feed shares the sampler's monotonic clock. Older
    # monitors have calendar timestamps, corrected by the polling interval.
    # A whole request may fit between the sensor and cursor reads. Project
    # both ends beyond the last point even if the wall clock changed meanwhile.
    start = row.get("started_monotonic")
    end = row.get("finished_monotonic")
    if start is not None and (end is not None or row["finished_at"] is None):
        return (
            _convert(clock, start * 1000, 1),
            _convert(clock, end * 1000, 1) if end is not None else None,
            True,
        )
    end = row["finished_at"]
    return row["started_at"] * 1000, end * 1000 if end is not None else None, False


def _calendar(
    row,
    start,
    end,
    book,
    tz,
    cutoffs,
    pending = None,
):
    """Keep the request's calendar separate from the poll's elapsed-time axis."""
    origin = row["started_monotonic"] * 1000
    elapsed = row["finished_monotonic"] * 1000 - origin
    wall = row["started_at"] * 1000
    span = row["finished_at"] * 1000 - wall
    # Allow for quantisation of the two independently sampled clocks. A
    # correction *during* the call leaves the time of midnight ambiguous.
    if span < 0 or abs(span - elapsed) > 2:
        dates = set()
        for at, mono in (
            (wall, row["started_monotonic"]),
            (wall + span, row["finished_monotonic"]),
            (start, row["started_monotonic"]),
            (end, row["finished_monotonic"]),
        ):
            if not cutoffs.deleted(at, tz, mono):
                dates.add(_day(at, tz))
        if len(dates) > 1:
            for day in dates:
                target = _row(book, day) if pending is None else pending.setdefault(day, {})
                target["usageIncomplete"] = True
        return None
    if elapsed <= 0:
        return None
    return wall, origin, span / elapsed if span else 1.0


def _duration(windows, left, right, cutoffs, tz, clock):
    """Union concurrent windows for each account independently, splitting at local midnight."""
    grouped = defaultdict(list)
    for account, start, end, calendar, timed in windows:
        # Sort on the original endpoints. Clipping two overlapping starts to
        # the replay boundary first can switch which calendar owns midnight.
        if start < right and end > left:
            grouped[account].append((start, end, calendar, timed))
    totals = defaultdict(float)
    for account, spans in grouped.items():
        through = left
        for start, end, calendar, timed in sorted(
            spans, key = lambda span: (span[0], span[2] is None, span[1])
        ):
            start = max(start, through)
            end = min(end, right)
            if start >= end:
                continue
            through = end
            # Clip and merge on the common elapsed-time axis first. A clock
            # correction outside this request must not move it across midnight.
            if calendar:
                wall, origin, scale = calendar
                start = wall + (_convert(clock, start, 0) - origin) * scale
                end = wall + (_convert(clock, end, 0) - origin) * scale
            for day, a, b in _daily(start, end, tz):
                if timed and cutoffs.elapsed:
                    # The request's own calendar can be on the other side of
                    # a clock adjustment from the deletion's calendar.
                    if not calendar:
                        # A running request is still on the sampler's axis.
                        boundary = cutoffs.on(day, timed = True)
                        a = max(a, _convert(clock, boundary, 1))
                    elif origin < cutoffs.latest_mono:
                        boundary = cutoffs.on(day, timed = True)
                        a = max(a, wall + (boundary - origin) * scale)
                elif a < cutoffs.latest:
                    a = max(a, cutoffs.on(day))
                if b > a:
                    if calendar:
                        totals[day, account] += (b - a) / scale
                    elif a >= clock[-1][0]:
                        totals[day, account] += b - a
                    else:
                        totals[day, account] += _convert(clock, b, 0) - _convert(clock, a, 0)
    return totals


def _row(book, day):
    _dated_rows(book, day)
    return book["days"][day]


def _tokens(day, row):
    if not row.get("generates_text", True):
        return
    tokens = row["completion_tokens"]
    if tokens is None or row["status"] != "completed" or row.get("partial_tokens"):
        day["usageIncomplete"] = True
    if tokens:
        _add(day.setdefault("usage", {}), row["account_id"], tokens, 0)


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
        self.clock = []

    def checkpoint(self, book, point, tz):
        """Only aggregate the uncredited suffix, never persist the live stream."""
        now = point["t"]
        rows = {}
        windows = []
        latest = now
        seen = set()
        clock = self.clock or [(now, point["mono"])]
        cutoffs = _Cutoffs(book)
        for row in self.future:
            account = row.get("account_id")
            if not account or row["id"] in seen:
                continue
            seen.add(row["id"])
            completed = row["finished_at"] * 1000
            if cutoffs.deleted(completed, tz, row.get("finished_monotonic")):
                continue
            _tokens(rows.setdefault(_day(completed, tz), {}), row)
            start, end, timed = _window(row, clock)
            calendar = _calendar(row, start, end, book, tz, cutoffs, rows) if timed else None
            windows.append((account, start, end, calendar, timed))
            latest = max(latest, end)
        for (day, account), ms in _duration(windows, now, latest, cutoffs, tz, clock).items():
            _add(rows.setdefault(day, {}).setdefault("usage", {}), account, 0, ms / 1000)
        return rows

    def observe(self, snapshot, book, point, previous, tz):
        now = point["t"]
        partial = snapshot["partial"] or not snapshot["logging_enabled"] or self.cursor is None
        self.cursor = snapshot["cursor"]
        entries = [*self.future, *snapshot["entries"]]
        self.future = []
        if previous is None:
            self.reset(now)
            # A request can finish between the sensor read and the first cursor read.
            clock = [(now, point["mono"])]
            self.future = [
                r for r in entries if r["finished_at"] is not None and _window(r, clock)[1] >= now
            ]
            return
        before = previous["t"]
        elapsed = point["mono"] - previous["mono"]
        jump = now < before or (now == before and elapsed > 0) or abs(now - before - elapsed) > 1000
        if jump:
            # Old wall timestamps cannot be compared to the new epoch. Keep
            # known completions and disallow replays of already settled IDs.
            recent = self.recent
            before = now - max(0, elapsed)
            self.reset(before)
            # Keep only deduplication keys, never overlap old wall-clock spans.
            self.recent = {
                key: (row[0], before, before, None, False) for key, row in recent.items()
            }
            _row(book, _day(now, tz))["usageIncomplete"] = True
        if not self.clock:
            self.clock.append((before, previous["mono"]))
        if now - before != elapsed:
            # Store only clock corrections, not one record per three-second poll.
            if self.clock[-1][0] < before:
                self.clock.append((before, previous["mono"]))
            self.clock.append((now, point["mono"]))
            if len(self.clock) > 4096:
                self.clock = self.clock[-2048:]
                self.floor = max(self.floor, self.clock[0][0])
        cutoffs = _Cutoffs(book)
        running, finished = {}, {}
        left = before
        for row in entries:
            key, account = row["id"], row.get("account_id")
            if not account or key in self.recent or key in finished:
                continue
            start, end, timed = _window(row, self.clock)
            if end is not None:
                completed = row["finished_at"] * 1000
                if jump and not timed:
                    # A legacy wall-only row cannot supply trustworthy elapsed
                    # time across the jump. Never move a future row backwards.
                    if end <= now and not cutoffs.deleted(end, tz):
                        _tokens(_row(book, _day(end, tz)), row)
                        finished[key] = (account, now, now, None, False)
                    continue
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
                running[key] = (account, start, now, None, timed)
                continue
            left = min(left, max(self.floor, end))
            calendar = _calendar(row, start, end, book, tz, cutoffs) if timed else None
            if calendar and key in self.running:
                # Only replay the provisional allocation if a day boundary
                # could move. Ordinary completions need no lookback.
                floor = min(start, calendar[0])
                ceiling = max(before, completed)
                if _day(floor, tz) != _day(ceiling, tz):
                    left = min(left, max(self.floor, start))
            finished[key] = (account, start, end, calendar, timed)
            if not cutoffs.deleted(completed, tz, row.get("finished_monotonic")):
                _tokens(_row(book, _day(completed, tz)), row)

        # A dropped running row is known only up to the last successful observation.
        for key in self.running.keys() - running.keys() - finished.keys():
            partial = True
            finished[key] = self.running[key]
        if partial:
            for day, a, _ in _daily(before, now, tz):
                if a >= cutoffs.latest or a >= cutoffs.on(day):
                    _row(book, day)["usageIncomplete"] = True

        # In the common case only the new interval needs a sweep. On late callbacks
        # subtract the old union before crediting the corrected one, including overlaps.
        old = {}
        windows = [*finished.values(), *running.values()]
        if left < before:
            old = _duration(
                [*self.recent.values(), *self.running.values()],
                left,
                before,
                cutoffs,
                tz,
                self.clock,
            )
            windows.extend(self.recent.values())
        current = _duration(windows, left, now, cutoffs, tz, self.clock)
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


def _bounds(period, first, last, today):
    if period == "custom":
        for day in (first, last):
            if (
                not isinstance(day, str)
                or len(day) != 10
                or date.fromisoformat(day).isoformat() != day
            ):
                raise ValueError("Invalid usage date")
        if first > last:
            raise ValueError("Invalid usage range")
        return first, last
    if first is not None or last is not None:
        raise ValueError("Unexpected usage dates")
    if period == "today":
        return today, today
    if period == "month":
        local = date.fromisoformat(today)
        end = monthrange(local.year, local.month)[1]
        return today[:8] + "01", today[:8] + str(end)
    if period == "all":
        return "0001-01-01", "9999-12-31"
    raise ValueError("Invalid usage period")


def _selected_days(days, period, first, last):
    if period == "all":
        return days.items()
    # A month needs at most 31 lookups. For a long or sparse range,
    # visit only stored dates regardless of the requested calendar span.
    if first[:7] == last[:7]:
        dates = (f"{first[:8]}{n:02}" for n in range(int(first[8:]), int(last[8:]) + 1))
        return ((day, days[day]) for day in dates if day in days)
    return ((day, row) for day, row in days.items() if first <= day <= last)


def _past_usage(days, period, first, last, today, cache):
    # Reuse closed calendar months across overlapping reports even when
    # their exact date ranges churn. Never include a partial month.
    months = cache.setdefault("usageMonths", {})
    selected = {}
    past = {}
    incomplete = False
    for day, row in _selected_days(days, period, first, last):
        if day == today:
            continue
        month = day[:7]
        if first[:7] < month < last[:7] and month < today[:7]:
            if month in months:
                selected[month] = months[month]
                continue
            group = selected.setdefault(month, [{}, False])
            amounts = group[0]
            group[1] |= bool(row.get("usageIncomplete") or row.get("split"))
        else:
            amounts = past
            incomplete |= bool(row.get("usageIncomplete") or row.get("split"))
        # The sampler can finish an older request concurrently. The service
        # validates the snapshot before publishing any result or cache entry.
        for key, values in row.get("usage", {}).copy().items():
            _add(amounts, key, *values)
    for month, (amounts, partial) in selected.items():
        incomplete |= partial
        for key, values in amounts.items():
            _add(past, key, *values)
        if len(amounts) <= 1024:
            months.pop(month, None)
            if len(months) >= 48:
                months.pop(next(iter(months)))
            months[month] = amounts, partial
    return past, incomplete


def report(
    book,
    today,
    cache,
    people,
    period = "all",
    first = None,
    last = None,
):
    """Read the selected daily totals, retaining no labels or unbounded range cache."""
    first, last = _bounds(period, first, last, today)
    days = book["days"]
    if first == last:
        row = days.get(first, {})
        return _result(row.get("usage", {}), people, row.get("usageIncomplete") or row.get("split"))

    # A small LRU lets multiple open reports alternate without scanning every
    # historic account-day. Today's amounts and the directory are always live.
    # The meter invalidates its cache whenever an older day is corrected or erased.
    ranges = cache.setdefault("usage" if period == "all" else "usageRanges", {})
    selection = (today, first, last)
    if ranges and next(iter(ranges))[0] != today:
        ranges.clear()
    cached = ranges.pop(selection, None)
    if cached is None:
        cached = _past_usage(days, period, first, last, today, cache)
    if len(ranges) >= 4:
        ranges.pop(next(iter(ranges)))
    ranges[selection] = cached
    past, incomplete = cached
    amounts = {key: list(v) for key, v in past.items()}
    if first <= today <= last:
        current = days.get(today, {})
        incomplete |= bool(current.get("usageIncomplete") or current.get("split"))
        for key, values in current.get("usage", {}).items():
            _add(amounts, key, *values)
    return _result(amounts, people, incomplete)


def _result(amounts, people, incomplete):
    # A slow aggregation can outlive a rename or removal. Resolve names last.
    if callable(people):
        people = people()
    result = dict(rows = public_rows(amounts, people))
    if incomplete:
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
