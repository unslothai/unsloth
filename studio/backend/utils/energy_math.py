# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Energy integration on the server's clock. Values in the public book match Studio v2.

Sample and request timestamps are epoch milliseconds. Integrate watts over actual
device timestamps, then correct for elapsed time using the monotonic timer. Only
the settled part of each interval is billable. A book belongs to one account and
session at a time. Private keys are volatile, never stored or sent to clients.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from copy import deepcopy
from datetime import datetime, timedelta
from typing import NamedTuple


# W * milliseconds -> kWh
_KWH = 3_600_000_000
_MAX_GAP = 15_000
_MAX_EPISODES = 128
_CPU_MAX_STEP = 3000  # Allow jitter around the 2 s LHM publication period.
_DAY = 86_400_000


class _Quote(NamedTuple):
    start: float
    end: float
    first: str
    date: str
    seconds: float
    cost: float
    tokens: int
    carried: int
    estimated: bool


def empty_sum():
    return dict(
        cpu = 0,
        gpu = 0,
        kwh = 0,
        seconds = 0,
        missing = 0,
        unpriced = 0,
        cost = 0,
        tokens = 0,
        pricedTokens = 0,
        genCost = 0,
        genSeconds = 0,
        incomplete = False,
    )


def new_book():
    return dict(days = {}, generation = empty_sum(), start = 0, end = 0, last = 0)


def _day(at, tz):
    return datetime.fromtimestamp(at // 1000, tz).date().isoformat()


def _span(book):
    # Intersect sensors on the projected elapsed-time axis. Public start/end
    # instead bound the calendar observations used for retention and erasure.
    return book.get("_span") or (book["start"], book["end"])


def _observe_time(book, at):
    """Include every observed request edge, even if the wall clock ran backwards."""
    if at < book["start"]:
        book["start"] = math.floor(at)
    if at > book["end"]:
        end = math.ceil(at)
        # Rounding a sub-millisecond finish up to midnight would erase the
        # group along with an unrelated day. Keep it in the observed minute.
        book["end"] = end - 1 if end > at and end % 60000 == 0 else end


def _deletion_limit(book):
    # Evaluate once per batch. A clock correction or replay can reorder cutoffs.
    return max((until for _, _, until in book.get("_deleted", ())), default = -math.inf)


class _Cutoffs:
    """Calendar dates select the range. Live events use the sampler's elapsed clock."""

    def __init__(self, book):
        self.ranges = book.get("_deleted", ())
        self.latest = _deletion_limit(book)
        self.elapsed = book.get("_deletedMono", ())
        self.latest_mono = max((at for _, _, at in self.elapsed), default = -math.inf)
        self.days = {}

    def on(
        self,
        day,
        timed = False,
    ):
        key = (day, timed)
        if key not in self.days:
            ranges = self.elapsed if timed else self.ranges
            self.days[key] = max(
                (at for first, last, at in ranges if first <= day <= last), default = -math.inf
            )
        return self.days[key]

    def deleted(
        self,
        at,
        tz,
        monotonic_seconds = None,
    ):
        if monotonic_seconds is not None and self.elapsed:
            mono = monotonic_seconds * 1000
            return mono <= self.latest_mono and mono <= self.on(_day(at, tz), timed = True)
        return at <= self.latest and at <= self.on(_day(at, tz))


def _after_deletion(
    book,
    left,
    right,
    tz,
    calendar = None,
):
    # Call only on a single date. A fractional cutoff must not discard
    # a whole subsequent pause or an unsettled diagnostic interval.
    if book.get("_deleted"):
        day = _day(left if calendar is None else calendar, tz)
        for first, last, until in book["_deleted"]:
            if first <= day <= last:
                left = max(left, until)
    return min(left, right)


def _remove_estimates(total, count):
    remaining = total.get("genEstimated", 0) - count
    if remaining > 0:
        total["genEstimated"] = remaining
    else:
        total.pop("genEstimated", None)


def erase(
    book,
    first,
    last,
    at = None,
    tz = None,
    mono = None,
):
    """Remove an inclusive range, including any price group that overlaps it."""
    if not first or not last or first > last:
        raise ValueError("Invalid date range")
    # Keep the exact event barrier in memory. Persisted sensor cursors
    # use integer milliseconds, so the first interval can straddle it.
    at = book["last"] if at is None else at
    # A late callback or a CPU reading from before deletion must not reopen that day.
    removed = book.setdefault("_deleted", [])
    removed[:] = [
        item for item in removed if not (first <= item[0] and last >= item[1] and at >= item[2])
    ]
    removed.append((first, last, at))
    if mono is not None:
        # A monotonic timestamp has meaning only for the current feed. Like
        # the request cursor this barrier never goes into a database row.
        elapsed = book.setdefault("_deletedMono", [])
        elapsed[:] = [r for r in elapsed if not (first <= r[0] and last >= r[1])]
        elapsed.append((first, last, mono))
    days = book["days"]
    dirty = book["_dirty"] = {date for date in days if first <= date <= last}
    if "_quotes" in book:
        # A late callback must not remove a second, unrelated quote after erasure.
        book["_quotes"] = deque(
            (q for q in book["_quotes"] if q.first > last or q.date < first),
            maxlen = book["_quotes"].maxlen,
        )
    deleted_rows = bool(dirty)
    for date in dirty:
        del days[date]
    for date, row in days.items():
        if date <= last:
            continue
        for name in ("sum", "run"):
            s = row[name]
            group = s.get("crossing")
            if group and group["first"] <= last:
                # The settings transaction shares unchanged dates with the
                # live meter. Detach only dates with a price to revoke.
                s = _writable_day(book, date)[name]
                for key, field in (
                    ("genSeconds", "seconds"),
                    ("genCost", "cost"),
                    ("pricedTokens", "tokens"),
                    ("carriedTokens", "carried"),
                ):
                    s[key] = max(0, s.get(key, 0) - group[field])
                _remove_estimates(s, group.get("genEstimated", 0))
                s["partialTokens"] = True
                del s["crossing"]
                dirty.add(date)
            elif deleted_rows and not group and s.get("carriedTokens"):
                # Legacy books have no itemised crossing amount to subtract.
                s = _writable_day(book, date)[name]
                s.update(
                    pricedTokens = 0, genCost = 0, genSeconds = 0, carriedTokens = 0, partialTokens = True
                )
                s.pop("genEstimated", None)
                dirty.add(date)
    if _day(book["start"], tz) <= last and _day(book["end"], tz) >= first:
        book.pop("_span", None)
        book.update(generation = empty_sum(), start = 0, end = 0, pending = False, running = [])
    tail = book.get("_tail")
    if tail and any(not first <= _day(edge.minute, tz) <= last for edge in tail.get("edges", ())):
        # A rounded sensor cursor can be on the erased date while an observed
        # part of its unsettled interval belongs to an adjacent day. Let the
        # normal settlement cuts filter each part on its own calendar.
        return
    if first <= _day(at, tz) <= last:
        if "_tail" in book:
            # At midnight the final seconds of yesterday may still be waiting
            # for a sensor. Keep those, with the deletion boundary above.
            pending = book["_tail"].get("diagnostics", {})
            oldest = min([book["last"], *pending.values()])
            if _day(oldest, tz) < first:
                return
        book["last"] = int(at)
        book.pop("_tail", None)
    elif first <= _day(book["last"], tz) <= last:
        # Preserve early readings from the following day. Drop all earlier boundaries.
        midnight = datetime.fromisoformat(last).replace(tzinfo = tz) + timedelta(days = 1)
        book["last"] = min(int(at), int(midnight.timestamp() * 1000))


def _watts(w):
    return w if type(w) in (int, float) and 0 <= w <= 1e9 else None


class _Curve:
    """An ordered measured polyline, integrated once across ascending cuts."""

    def __init__(
        self,
        points,
        estimates = None,
    ):
        self.points = points
        self.i = 1
        self.estimates = estimates or {}
        self.estimated = False
        # Both billing and deferred diagnostics must split at every break and
        # resumption. Otherwise an unrelated request edge can change host Wh.
        self.stops = []
        self.broken = set()
        if points:
            self.stops.append(points[0][0])
            for i in range(1, len(points)):
                a, x = points[i - 1]
                b, y = points[i]
                if b - a > _MAX_GAP or x is None or y is None:
                    self.broken.add(i)
                    self.stops.extend((a, b))
            self.stops.append(points[-1][0])

    def tail(self, at):
        # Keep a sample on the left of the clipping boundary for interpolation.
        i = len(self.points) - 1
        while i > 0 and self.points[i][0] > at:
            i -= 1
        return self.points[i:]

    def spans(self, left, right):
        """Clip the affected knot pairs, never an entire poll or request."""
        if not self.estimates:
            return None
        spans = []
        for i in range(min(self.i, len(self.points) - 1), 0, -1):
            end = self.points[i][0]
            if end <= left:
                break
            start = self.points[i - 1][0]
            if start < right and start < end and start in self.estimates:
                spans.append((max(start, left), min(end, right), self.estimates[start]))
        spans.reverse()
        return spans

    def energy(self, left, right):
        """kWh, or None unless the entire interval has coverage."""
        self.estimated = False
        if left >= right:
            return None
        total = 0
        while self.i < len(self.points):
            a, x = self.points[self.i - 1]
            b, y = self.points[self.i]
            if b <= left:
                self.i += 1
                continue
            if left < a or self.i in self.broken:
                return None
            end = min(right, b)
            if self.estimates and a in self.estimates:
                self.estimated = True
            mean = x + (y - x) * ((left - a) + (end - a)) / (2 * (b - a))
            total += mean * (end - left)
            if end == right:
                return total / _KWH
            self.i += 1
            left = end
        return None


def _trace(data, limit):
    if not isinstance(data, (list, tuple)) or len(data) > limit:
        return []
    points = []
    for pair in data:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return []
        at, w = pair
        if type(at) not in (int, float) or not abs(at) <= 1e15 or _watts(w) is None:
            return []
        if points and at <= points[-1][0]:
            return []
        points.append((at, w))
    return points


def _sensor_trace(book, a, z, field, flag, limit):
    # Once history is available, a driver retry can last many polls. Remember
    # the capability, not the samples, until the session or device changes.
    trace = _trace(z.get(field), limit)
    if not book.get(flag) and (
        len(trace) >= 2 or (field in a and len(_trace(a[field], limit)) >= 2)
    ):
        book[flag] = True
    return trace


def _package_curve(points, t, x, additions, estimates):
    if points[-1][1] is None:
        # A cached GPU can still be holding measured CPU time before the
        # break. Keep it and clip only the resumed line at its arrival.
        cut = points[-1][0]
        knots = [(t, x), *additions]
        i = bisect_right(knots, (cut, math.inf))
        additions = knots[i:]
        if i:
            t, x = knots[i - 1]
            if t == cut:
                points.append((t, x))
            elif additions and additions[0][0] - t <= _MAX_GAP:
                u, y = additions[0]
                points.append((cut, x + (y - x) * ((cut - t) / (u - t))))
                if t in estimates:
                    estimates[cut] = estimates[t]
    points.extend(additions)
    return _Curve(points, estimates)


def _resume_package(points, estimates, trace, start, end, watts, polled):
    # A failed poll does not invalidate independently covered spans on
    # either side. Each new run begins with an explicit discontinuity.
    if end > start and trace:
        knots = [(ts, w) for ts, w in trace if start <= ts < end]
        if watts is not None:
            knots.append((end, watts))
        covered = False
        for (t, x), (u, y) in zip(knots, knots[1:]):
            if u - t > _CPU_MAX_STEP:
                continue
            if not covered or points[-1][0] != t:
                points.extend(((t, None), (t, x)))
            points.append((u, y))
            covered = True
        if covered and points[-1][0] == end:
            return _Curve(points, estimates), int(end), False
        if watts is not None and trace[-1] == (end, watts) and points[-1][0] < end:
            # A lone recovered publication cannot prove any earlier power.
            # Close the gap at its stamp and let the next valid point settle
            # the tail. A final read still closes all unproved time as missing.
            points.extend(((end, None), (end, watts)))
            return _Curve(points, estimates), int(end), False
    points.append((polled, None))
    return _Curve(points, estimates), polled, False


def _package(book, a, z, tail, finalize):
    t = a.get("cpuStamp") if a.get("cpuStamp") is not None else a["t"]
    u = z.get("cpuStamp") if z.get("cpuStamp") is not None else z["t"]
    x, y = _watts(a.get("cpu")), _watts(z.get("cpu"))
    if type(t) not in (int, float) or not 0 <= a["t"] - t <= 8000:
        t, x = a["t"], None
    if type(u) not in (int, float) or not 0 <= z["t"] - u <= 8000:
        u, y = z["t"], None
    points = list(tail.get("cpu", [])) or [(t, x)]
    estimates = dict(tail.get("cpuEstimates", {}))
    trace = _sensor_trace(book, a, z, "cpuTrace", "_cpuHistory", 32)
    if tail.get("cpuWait"):
        # A failed mapping read can leave the background history intact.
        # Require the same anchor and an unbroken run of LHM publications
        # through the failed poll. Two endpoints alone cannot prove coverage.
        t, x = tail["cpuWait"]
        if y is not None and u > a["t"] and (t, x) in trace:
            recovered = [(ts, w) for ts, w in trace if t < ts < u]
            recovered.append((u, y))
            if all(
                0 < b[0] - a[0] <= _CPU_MAX_STEP for a, b in zip([(t, x), *recovered], recovered)
            ):
                return _package_curve(points, t, x, recovered, estimates), int(u), False
        # No continuous chain. Start at the pending anchor so a complete
        # prefix is retained even when a later pair crosses a genuine gap.
        # A conflicting anchor could belong to a replacement sensor.
        # In that case only trust publications after the failed poll.
        if any(ts == t and w != x for ts, w in trace):
            t = a["t"]
        return _resume_package(points, estimates, trace, t, u, y, z["t"])
    if x is not None and not finalize and z.get("cpu") is None and z.get("cpuStamp") is None:
        # Hold only one poll. An absent CPU at startup never delays billing.
        return _Curve(points, estimates), int(t), (t, x)
    if x is None or y is None or u < t:
        start = t if x is not None and y is None else a["t"]
        return _resume_package(points, estimates, trace, start, u, y, z["t"])
    additions = [(ts, w) for ts, w in trace if t < ts < u]
    if u > t:
        additions.append((u, y))
    if trace or book.get("_cpuHistory"):
        # A longer collection interval can contain a missing publication
        # even though both poll endpoints are valid. A provider can also
        # lose its entire history between two otherwise valid observations.
        last = t
        for ts, _ in additions:
            if ts - last > _CPU_MAX_STEP:
                estimates[last] = "cadence" if trace and trace[0][0] <= last else "fallback"
            last = ts
    return _package_curve(points, t, x, additions, estimates), int(u), False


def _nvml_holes(points, first, last, estimates):
    return {
        l: estimates.get(l, "cadence" if first <= l and r <= last else "fallback")
        for (l, _), (r, _) in zip(points, points[1:])
        # Preserve unresolved pieces of a gap split by SMI until a new
        # ring covers the prefix. Each piece may be shorter than 500 ms.
        if (r - l > 500 and r >= first) or (l < first and l in estimates)
    }


def _gpu_sample(sample):
    stamp = sample.get("gpuStamp")
    if stamp is None:
        stamp = sample["t"]
    if type(stamp) not in (int, float) or not 0 <= sample["t"] - stamp <= _MAX_GAP:
        return sample["t"], None
    return stamp, _watts(sample.get("gpu"))


def _nvml_anchor(trace, start, end):
    # A missing SMI endpoint is recoverable only when the independent
    # single-GPU history covers the poll, allowing normal publication lag.
    if len(trace) < 2 or not (start < trace[-1][0] <= end + 500 and end - trace[-1][0] <= 500):
        return None
    i = bisect_right(trace, (start, math.inf)) - 1
    if i < 0 or any(trace[j][0] - trace[j - 1][0] > 500 for j in range(i + 1, len(trace))):
        return None
    t, x = trace[i]
    u, y = trace[i + 1]
    return x + (y - x) * ((start - t) / (u - t))


class _GpuEndpoint(NamedTuple):
    """A poll fallback can be replaced by later, denser driver history."""

    at: float
    watts: float | None


def _device(book, a, z, tail):
    t, x = _gpu_sample(a)
    u, y = _gpu_sample(z)
    start = tail.get("gpuStart", a["t"])
    same = a.get("gpuSet") == z.get("gpuSet")
    trace = _sensor_trace(book, a, z, "gpuTrace", "_gpuHistory", 512) if same else []
    usable = same and x is not None and y is not None
    if not usable and trace and z.get("gpuSet"):
        anchor = _nvml_anchor(trace, a["t"], z["t"])
        if anchor is not None:
            t, x = a["t"], anchor
            usable = True
    points = list(tail.get("gpu", [])) or [_GpuEndpoint(t, x)]
    estimates = tail.get("gpuEstimates", {})
    if not usable:
        # A later overlapping NVML ring belongs to the new device set.
        # Mark the break even if CPU lag postpones settlement of this gap.
        points.append((z["t"], None))
        return _Curve(points, estimates = estimates), z["t"]
    barrier = max((t for t, w in points if w is None), default = -math.inf)
    if barrier == a["t"]:
        points.append(_GpuEndpoint(a["t"], x))
    if len(trace) >= 2 and max(start, barrier) < trace[-1][0] <= z["t"] + 500:
        # Reuse the previously retained prefix when the eight-second NVML
        # ring rolled past a delayed package boundary. Never count the
        # overlapping portion twice or replace known pulses with idle watts.
        join = max(start, trace[0][0])
        left = max(0, bisect_right(trace, (join, math.inf)) - 1)
        if barrier >= trace[left][0]:
            joined = [p for p in points if p[0] <= barrier] + [p for p in trace if p[0] > barrier]
        else:
            joined = [p for p in points if p[0] < trace[left][0]] + trace[left:]
        # A missing stretch only degrades the segment between its two
        # nearest knots. Keep intervening peaks and flag affected quotes.
        if z["t"] - joined[-1][0] > 500:
            # Late NVML samples can advance only as far as the preceding
            # poll. Preserve both measured endpoints after the last knot.
            for stamp, watts in ((t, x), (u, y)):
                if stamp > joined[-1][0]:
                    joined.append(_GpuEndpoint(stamp, watts))
        through = min(z["t"], int(joined[-1][0]))
        if through > start:
            # Merge still-unsettled device observations before classifying
            # holes. Even a sub-500 ms omission can hide a short burst.
            edge = max(barrier, trace[left][0])
            endpoints = []
            if len(points) > 1 and points[-1][0] > edge:
                known = {at for at, _ in joined}
                extra = []
                for p in points:
                    at = p[0]
                    if not edge < at < through or at in known:
                        continue
                    if isinstance(p, _GpuEndpoint):
                        endpoints.append(p)
                    else:
                        extra.append(p)
                if extra:
                    joined.extend(extra)
                    joined.sort(key = lambda p: p[0])
            holes = _nvml_holes(joined, trace[left][0], trace[-1][0], estimates)
            # A poll endpoint can refine the energy inside a driver gap,
            # but cannot turn two shorter pieces into measured coverage.
            if endpoints and holes:
                fallback = []
                for p in endpoints:
                    i = bisect_right(joined, (p.at, math.inf))
                    before = joined[i - 1][0]
                    if before in holes:
                        holes[p.at] = holes[before]
                        fallback.append(p)
                if fallback:
                    joined.extend(fallback)
                    joined.sort(key = lambda p: p[0])
            return _Curve(joined, estimates = holes), through
    # Hold the unsettled tail while the system cache returns the same
    # publication. Only a later device sample can close the integral.
    stalled = book.get("_gpuHistory")
    for stamp, watts in ((t, x), (u, y)):
        previous = points[-1][0]
        if stamp > previous:
            # A stalled or lost NVML ring leaves the same gap as a truncated one.
            # Plain SMI samplers have no history and no such gap.
            if stalled and stamp - previous > 500:
                estimates = {**estimates, previous: "fallback"}
            points.append(_GpuEndpoint(stamp, watts))
    return _Curve(points, estimates = estimates), max(start, min(z["t"], int(points[-1][0])))


def _tariff(plan, at, tz):
    clock = datetime.fromtimestamp(at // 1000, tz)
    hhmm = f"{clock.hour:02}:{clock.minute:02}"
    slots = plan["slots"]
    i, hi = 0, len(slots)
    while i + 1 < hi:
        mid = (i + hi) // 2
        if slots[mid]["start"] <= hhmm:
            i = mid
        else:
            hi = mid
    price = plan["rates"][slots[i]["zone"]]
    return None if price == "" else float(str(price).replace(",", "."))


def _rows(book, at, tz):
    return _dated_rows(book, _day(at, tz))


def _writable_day(book, date):
    row = book["days"].get(date)
    shared = book.get("_sharedDays")
    if row is not None and shared is not None and shared.get(date) is row:
        row = book["days"][date] = deepcopy(row)
    # Restore optional diagnostics before changing a lazily loaded day.
    if row and "_details" in row:
        row.update(row["_details"]())
        del row["_details"]
    return row


def _dated_rows(book, date):
    book["_dirty"].add(date)
    row = _writable_day(book, date)
    if not row:
        row = book["days"][date] = {
            "sum": empty_sum(),
            "run": empty_sum(),
            "session": book["session"],
        }
    elif row["session"] != book["session"]:
        row.update(session = book["session"], run = empty_sum())
    return row["sum"], row["run"]


def _credit(
    targets,
    request,
    partial = False,
):
    for s in targets:
        s.setdefault("pricedTokens", 0 if s["incomplete"] else s["tokens"])
        s["tokens"] += max(0, request.get("tokens") or 0)
        if partial:
            s["partialTokens"] = True


def _revoke_overlaps(book, events):
    """Sweep both ordered lists just once, even for an entire late API buffer."""
    quotes = book["_quotes"]
    windows = sorted(
        (q["start"], q["end"])
        for q in events
        if q["start"] < quotes[-1].end and q["end"] > quotes[0].start
    )
    if not windows:
        return
    keep = deque(maxlen = quotes.maxlen)
    i = 0
    for quote in quotes:
        while i < len(windows) and windows[i][1] <= quote.start:
            i += 1
        if i == len(windows) or windows[i][0] >= quote.end:
            keep.append(quote)
            continue
        row = _writable_day(book, quote.date)
        book["_dirty"].add(quote.date)
        for s in (row["sum"], row["run"]):
            s["pricedTokens"] -= quote.tokens
            s["genSeconds"] = max(0, s["genSeconds"] - quote.seconds) if s["pricedTokens"] else 0
            s["genCost"] = max(0, s["genCost"] - quote.cost) if s["pricedTokens"] else 0
            if quote.estimated:
                _remove_estimates(s, 1)
            s["partialTokens"] = True
            if quote.first != quote.date:
                s["carriedTokens"] -= quote.carried
                crossing = s.get("crossing")
                if crossing and crossing["tokens"] > quote.tokens:
                    crossing["seconds"] -= quote.seconds
                    crossing["cost"] = max(0, crossing["cost"] - quote.cost)
                    crossing["tokens"] -= quote.tokens
                    crossing["carried"] -= quote.carried
                    if quote.estimated:
                        _remove_estimates(crossing, 1)
                else:
                    s.pop("crossing", None)
            if crossing := s.get("crossing"):
                # Subtracting a later quote can round the aggregate below
                # its surviving midnight component and block every checkpoint.
                for total, part in (("genSeconds", "seconds"), ("genCost", "cost")):
                    if s["pricedTokens"] == crossing["tokens"]:
                        s[total] = crossing[part]
                    else:
                        s[total] = max(s[total], crossing[part])
    book["_quotes"] = keep


def _unpriced(book, request, tz):
    start, end = request["start"], request["end"]
    opened, completed = request.get("opened", start), request.get("completed", end)
    _credit(_rows(book, completed, tz), request, True)
    group_start, group_end = _span(book)
    if start < group_end and end > group_start:
        g = book["generation"]
        g["tokens"] += max(0, request.get("tokens") or 0)
        g.update(pricedTokens = 0, incomplete = True, partialTokens = True)
        if end > group_end:
            book["_span"] = (group_start, end)
    elif end >= group_end:
        book["_span"] = (min(start, end), end)
        g = empty_sum()
        g.update(tokens = max(0, request.get("tokens") or 0), incomplete = True, partialTokens = True)
        book.update(
            generation = g,
            start = math.floor(opened),
            end = math.floor(opened),
            pending = False,
            running = [],
        )
    else:
        return
    _observe_time(book, opened)
    _observe_time(book, completed)


def _gap(row, left, right, seconds, reason):
    """Keep the most recent episodes without affecting the full daily totals."""
    gaps = row.setdefault("gaps", [])
    if gaps and gaps[-1]["end"] == left and gaps[-1]["reason"] == reason:
        gaps[-1]["end"] = right
        gaps[-1]["seconds"] += seconds
        return
    gaps.append(dict(start = left, end = right, seconds = seconds, reason = reason))
    if len(gaps) > _MAX_EPISODES:
        del gaps[0]
        row["gapsTruncated"] = True


def _coverage():
    return dict(measured = 0, interpolated = 0, missing = 0)


def _interpolation(row, start, end, seconds, source, reason):
    """Collapse request cuts, even where an episode in the other stream overlaps."""
    events = row.setdefault("interpolations", [])
    for i in range(len(events) - 1, -1, -1):
        previous = events[i]
        if previous["source"] == source:
            if previous["end"] == start and previous["reason"] == reason:
                previous["end"] = end
                previous["seconds"] += seconds
                if i < len(events) - 1:
                    events.append(events.pop(i))
                return
            break
    events.append(dict(start = start, end = end, seconds = seconds, source = source, reason = reason))
    if len(events) > _MAX_EPISODES:
        del events[0]
        row["interpolationTruncated"] = True


def _begin_quality(row):
    if "quality" not in row:
        row["quality"] = dict(**_coverage(), cpu = None, gpu = None)
        if row["sum"]["seconds"] or row["sum"]["missing"]:
            row["quality"]["partial"] = True


def _quality(
    row,
    mode,
    seconds,
    no_cpu,
    no_gpu,
    cpu = None,
    gpu = None,
    scale = 1,
):
    """Partition billed time. Each device covers just the time it was selected.

    Missing takes precedence over interpolation at the meter. An estimate on
    the healthy device still counts there even if the other input was absent.
    """
    quality = row["quality"]
    for name, absent, spans in (("cpu", no_cpu, cpu), ("gpu", no_gpu, gpu)):
        if mode not in ("both", name):
            continue
        sensor = quality[name]
        if sensor is None:
            sensor = quality[name] = _coverage()
        if absent:
            sensor["missing"] += seconds
        elif not spans:
            sensor["measured"] += seconds
        else:
            duration = 0
            for start, end, reason in spans:
                part = (end - start) * scale / 1000
                duration += part
                _interpolation(row, start, end, part, name, reason)
            sensor["interpolated"] += duration
            sensor["measured"] += max(0, seconds - duration)
    if no_cpu or no_gpu:
        quality["missing"] += seconds
    elif not cpu and not gpu:
        quality["measured"] += seconds
    else:
        # Count the union, not the sum, of the two devices' interpolation windows.
        last = -math.inf
        duration = 0
        for start, end, _ in sorted(cpu + gpu) if cpu and gpu else cpu or gpu:
            duration += max(0, end - max(start, last))
            last = max(end, last)
        estimated = duration * scale / 1000
        quality["interpolated"] += estimated
        quality["measured"] += max(0, seconds - estimated)


def _window_quality(row, mode, left, right, no_cpu, no_gpu, cpu, gpu, scale):
    seconds = (right - left) * scale / 1000
    cpu_spans = None if no_cpu or mode == "gpu" else cpu.spans(left, right)
    gpu_spans = None if no_gpu or mode == "cpu" else gpu.spans(left, right)
    _quality(row, mode, seconds, no_cpu, no_gpu, cpu_spans, gpu_spans, scale)


def _lost_time(row, mode, seconds):
    _begin_quality(row)
    _quality(row, mode, seconds, True, True)


def _missing(book, left, right, elapsed, tz, reason, mode, edits):
    # A wall-clock correction must not create hours of fictitious consumption.
    if elapsed <= 0:
        return
    if right <= left or abs(right - left - elapsed) > 1000 or elapsed > 366 * _DAY:
        date = _day(right, tz)
        targets = _dated_rows(book, date)
        # A settings save at a clock correction applies to the next interval.
        previous = edits[-1]["before"]["mode"] if edits else mode
        _lost_time(book["days"][date], previous, elapsed / 1000)
        for s in targets:
            s["missing"] += elapsed / 1000
            s["partialTokens"] = True
        # A jump invalidates the old wall-clock timestamp. Anchor the
        # monotonic interval at the first observation on the corrected clock.
        _gap(book["days"][date], right - elapsed, right, elapsed / 1000, reason)
        return
    pos = left
    i = 0
    while pos < right:
        while i < len(edits) and edits[i]["at"] <= pos:
            i += 1
        local = datetime.fromtimestamp(pos // 1000, tz)
        midnight = (local + timedelta(days = 1)).replace(hour = 0, minute = 0, second = 0, microsecond = 0)
        end = min(right, int(midnight.timestamp() * 1000))
        if end <= pos:
            end = right
        selected = mode
        if i < len(edits):
            end = min(end, edits[i]["at"])
            selected = edits[i]["before"]["mode"]
        pos = _after_deletion(book, pos, end, tz)
        if pos < end:
            date = local.date().isoformat()
            seconds = (end - pos) / (right - left) * elapsed / 1000
            targets = _dated_rows(book, date)
            _lost_time(book["days"][date], selected, seconds)
            for s in targets:
                s["missing"] += seconds
                s["partialTokens"] = True
            _gap(book["days"][date], pos, end, seconds, reason)
        pos = end


def request_window(row, previous, sample):
    """Place private monotonic request edges on the sampler's calendar axis."""
    start = row.get("started_monotonic")
    end = row.get("finished_monotonic")
    if start is None or (end is None and row["finished_at"] is not None):
        # Compatibility with older account feeds without monotonic timestamps.
        finish = row["finished_at"]
        return row["started_at"] * 1000, finish * 1000 if finish is not None else None
    now = sample["mono"]
    elapsed = now - previous["mono"] if previous else 0
    wall = sample["t"] - previous["t"] if previous else 0

    def project(at):
        delta = at * 1000 - now
        if elapsed > 0 and wall > 0 and delta < 0:
            # The integration step multiplies calendar durations by elapsed /
            # wall. Undo that scaling only on this measured polling interval.
            if delta < -elapsed:
                return previous["t"] + (delta + elapsed)
            delta *= wall / elapsed
        return sample["t"] + delta

    return project(start), project(end) if end is not None else None


def _requests(book, events, tz, until, interrupted):
    # A single collector emits deltas, but allow a bounded retry of the
    # previous cursor without ever crediting the same completion twice.
    seen = book.setdefault("_seen", {})
    by_id = {}
    cutoffs = _Cutoffs(book)
    for i, q in enumerate(events):
        name = q.get("id") or i
        if (
            name in seen
            or q["done"]
            and cutoffs.deleted(q.get("completed", q["end"]), tz, q.get("finished_monotonic"))
        ):
            continue
        by_id[name] = q
    for name, q in by_id.items():
        if q["done"] and (q["end"] <= until or interrupted) and q.get("id"):
            seen[name] = None
    if len(seen) > 4096:
        book["_seen"] = dict.fromkeys(list(seen)[-2048:])
    events = list(by_id.values())
    if events and book.get("_quotes"):
        _revoke_overlaps(book, events)
    return events


def _close(book, at, tz, date, targets):
    g = book["generation"]
    # A backward midnight crossing can finish a group before a date it
    # touched. The daily ledger can revoke only forward carry. Preserve
    # energy, cost and raw tokens without publishing an irreversible quote.
    if book["end"] // 60000 != book["start"] // 60000 and _day(book["end"], tz) > date:
        g["incomplete"] = True
    if g["incomplete"] or not g["tokens"]:
        for s in targets:
            s["partialTokens"] = True
        return
    first = min(date, _day(book["start"], tz))
    carried = g["tokens"] - (book["groupDayTokens"] if book.get("groupDay") == date else 0)
    g["pricedTokens"] = g["tokens"]
    # Retain only the amounts needed to revoke quotes for one API buffer.
    # No prompts, IDs or request payloads are added to the archive.
    if "_quotes" not in book:
        book["_quotes"] = deque(maxlen = 1024)
    estimated = g.get("estimated", False)
    book["_quotes"].append(
        _Quote(
            _span(book)[0],
            at,
            first,
            date,
            g["genSeconds"],
            g["genCost"],
            g["tokens"],
            carried,
            estimated,
        )
    )
    for s in targets:
        s["pricedTokens"] = s.get("pricedTokens", 0) + g["tokens"]
        s["genSeconds"] += g["genSeconds"]
        s["genCost"] += g["genCost"]
        # Generation prices are credited on completion, possibly on a different
        # day from the interpolated energy. Keep their contributions reversible.
        if estimated:
            s["genEstimated"] = s.get("genEstimated", 0) + 1
        if first != date:
            s["carriedTokens"] = s.get("carriedTokens", 0) + carried
            # A clock rollback or a restart can repeat the same midnight.
            # Erasing its first day must revoke all of these contributions.
            crossing = s.setdefault(
                "crossing", dict(first = first, seconds = 0, cost = 0, tokens = 0, carried = 0)
            )
            crossing["first"] = min(first, crossing["first"])
            crossing["seconds"] += g["genSeconds"]
            crossing["cost"] += g["genCost"]
            crossing["tokens"] += g["tokens"]
            crossing["carried"] += carried
            if estimated:
                crossing["genEstimated"] = crossing.get("genEstimated", 0) + 1


def _charge(s, cpu, gpu, seconds, plan, rate, signature, estimated, missing):
    mode = plan["mode"]
    s["meter"] = signature if s.get("meter", signature) == signature else "*"
    s["cpu"] += cpu or 0
    s["gpu"] += gpu or 0
    if missing:
        s["missing"] += seconds
        return None
    if estimated:
        s["estimated"] = True
    kwh = (0 if mode == "gpu" else cpu) + (0 if mode == "cpu" else gpu)
    kwh = (kwh + plan["extra"] * seconds / 3_600_000) * 100 / plan["efficiency"]
    s["seconds"] += seconds
    s["kwh"] += kwh
    if rate is None:
        s["unpriced"] += kwh
        return None
    cost = kwh * rate
    s["cost"] += cost
    return cost


def _number(x):
    return str(int(x)) if int(x) == x else str(x)


class _CalendarSpan(NamedTuple):
    start: float
    end: float
    minute: int
    alternative: int | None


def _minute_edges(a, z, events, host, edges):
    """Keep the host's observed calendar, including a minute crossed twice.

    Sensor and request durations stay on the projected axis. Only the day
    and price need a correction, shared by every account and sensor.
    """
    t, u = a["t"], z["t"]
    if z.get("mono") is None or a.get("mono") is None:
        return
    elapsed = z["mono"] - a["mono"]
    # Larger discontinuities already take the gap path in record().
    if (t - 1000) // 60000 == (u + 1000) // 60000:
        return
    anchors = {}

    def anchor(projected, wall, *, opening):
        if wall is None or projected is None or abs(projected - wall) > 1001:
            return
        # A request can end in the exact millisecond of the poll. Use that
        # observation for the interval on its left, not the next clock step.
        inside = t <= projected < u if opening else t < projected <= u
        if inside:
            anchors[projected] = wall

    if host:
        for row in host:
            if row.get("started_monotonic") is None:
                continue
            start, end = request_window(row, a, z)
            anchor(start, row["started_at"] * 1000, opening = True)
            if end is not None:
                anchor(end, row["finished_at"] * 1000, opening = False)
    else:
        # Single-account collectors can lack a shared activity feed.
        for q in events:
            anchor(q["start"], q.get("opened"), opening = True)
            if q["done"]:
                anchor(q["end"], q.get("completed"), opening = False)

    # Opposite clock steps can cancel between polls. A request can still
    # place part of the interval on the other side of a tariff or midnight.
    if elapsed == u - t and all(at == wall for at, wall in anchors.items()):
        return

    def span(
        start,
        end,
        minute,
        alternative = None,
    ):
        if end <= start or (alternative is None and minute <= start and end <= minute + 60000):
            return
        if (
            edges
            and edges[-1].end == start
            and edges[-1].minute == minute
            and edges[-1].alternative == alternative
        ):
            edges[-1] = edges[-1]._replace(end = end)
        else:
            edges.append(_CalendarSpan(start, end, minute, alternative))

    l, lo = t, anchors.pop(t, t)
    anchors.setdefault(u, u)
    for r in sorted(anchors):
        hi = anchors[r]
        before = int(lo // 60000) * 60000
        after = int(hi // 60000) * 60000
        if before == after:
            span(l, r, before)
        elif before < after:
            cut = l + (after - lo) * (r - l) / (hi - lo)
            ambiguous = abs(hi - lo - (r - l) * elapsed / (u - t)) > 2
            span(l, cut, before, after if ambiguous else None)
            span(cut, r, after, before if ambiguous else None)
        else:
            # A backward step can happen anywhere between the observations.
            # Split the unobserved bracket evenly and mark only affected
            # calendar totals as estimates, never a completed earlier reply.
            cut = (l + r) / 2
            span(l, cut, before, after)
            span(cut, r, after, before)
        l, lo = r, hi


def _calendar(at, edges):
    # Ordered, non-overlapping spans. Only look up exceptions when present.
    i = bisect_right(edges, (at, math.inf)) if edges else 0
    if i and at < edges[i - 1].end:
        edge = edges[i - 1]
        return edge.minute, edge.alternative, edge.end
    return at, None, edges[i].start if i < len(edges) else math.inf


def _supplement(
    book,
    field,
    curve,
    left,
    end,
    weights,
    tz,
    edges = None,
):
    if edges is None:
        edges = []
    # In single-device mode the other sensor's diagnostics can lag billing.
    # Revisit only that component; never add billed kWh or seconds twice.
    start_at, end_at = _span(book)
    index = 0
    while left < end:
        while index + 1 < len(weights) and weights[index][0] <= left:
            index += 1
        through, scale, _ = weights[index]
        calendar, _, cut = _calendar(left, edges)
        right = min(end, through, (left // 60000 + 1) * 60000, cut)
        stop = bisect_right(curve.stops, left)
        if stop < len(curve.stops):
            right = min(right, curve.stops[stop])
        if left < start_at < right:
            right = start_at
        if left < end_at < right:
            right = end_at
        left = _after_deletion(book, left, right, tz, calendar)
        amount = curve.energy(left, right)
        if amount is not None:
            for s in _rows(book, calendar, tz):
                s[field] += amount * scale
            if start_at <= left and right <= end_at:
                book["generation"][field] += amount * scale
        left = right


def _settle(book, plan, left, right, cpu, gpu, events, edits, weights, tz, boundaries, edges):
    """Sweep request edges once. Overlapping generations share a single charge."""
    prior = set(book.get("running", ())) if book.get("pending") else set()
    lost = prior.difference(q.get("id") for q in events)
    if lost:
        book["generation"]["incomplete"] = True
    cuts = {left, right}
    cuts.update(range((left // 60000 + 1) * 60000, right, 60000))
    cuts.update(edit["at"] for edit in edits if left < edit["at"] < right)
    cuts.update(at for at, _, _ in weights if left < at < right)
    cuts.update(at for at in boundaries if left < at < right)
    cuts.update(at for edge in edges for at in (edge.start, edge.end) if left < at < right)
    cuts.update(at for at in cpu.stops if left < at < right)
    cuts.update(at for at in gpu.stops if left < at < right)
    limit = _deletion_limit(book)
    if left < limit:
        cuts.update(at for _, _, at in book.get("_deleted", ()) if left < at < right)
    # Request boundaries affect prices, but do not produce new sensor data.
    # Batch coverage across those cuts, except if input availability changes.
    coverage_edges = cuts.copy() if events else cuts
    coverage_start = left
    lost_cpu = lost_gpu = False
    starts, ends, instants = {}, {}, {}
    for q in events:
        start, end = q["start"], q["end"] if q["done"] else right
        if q["done"] and (end <= left or end < start):
            _unpriced(book, q, tz)
        elif start == end and q["done"] and end <= right:
            instants.setdefault(end, []).append(q)
            cuts.add(end)
        elif start < right and end > left:
            start, end = max(start, left), min(end, right)
            cuts.update((start, end))
            starts.setdefault(start, []).append(q)
            ends.setdefault(end, []).append(q)
    active = set()
    carry = set()
    minute, rate, targets = None, None, None
    pos = weight = 0
    l = left
    for r in sorted(cuts)[1:]:
        while pos < len(edits) and edits[pos]["at"] <= l:
            pos += 1
        current = edits[pos]["before"] if pos < len(edits) else plan
        calendar, alternative, _ = _calendar(l, edges) if edges else (l, None, None)
        if minute != (calendar // 60000, pos):
            minute = (calendar // 60000, pos)
            # All the request edges in this minute share the same daily
            # rows and rate. Resolve the local calendar once per minute.
            current_date, targets = _day(calendar, tz), None
            signature = "%s/%s/%s" % (
                current["mode"],
                _number(current["extra"]),
                _number(current["efficiency"]),
            )
            rate = (
                _tariff(current, calendar, tz) if current["currency"] == plan["currency"] else None
            )
        while weight + 1 < len(weights) and weights[weight][0] <= l:
            weight += 1
        _, factor, uncertain = weights[weight]
        seconds = (r - l) * factor / 1000
        cpu_part = cpu.energy(l, r)
        gpu_part = gpu.energy(l, r)
        if cpu_part is not None:
            cpu_part *= factor
        if gpu_part is not None:
            gpu_part *= factor
        opening = starts.get(l, ())
        continuing = l == left and prior.intersection(q.get("id") for q in opening)
        if opening and not active and not continuing:
            opened = math.floor(opening[0].get("opened", l))
            book.update(
                generation = empty_sum(), start = opened, end = opened, groupDayTokens = 0, _span = (l, l)
            )
        g = book["generation"]
        for q in opening:
            active.add(id(q))
            _observe_time(book, q.get("opened", l))
            if q.get("partial") or (q["start"] < left and q.get("id") not in prior):
                g["incomplete"] = True
        if active:
            book["_span"] = (_span(book)[0], r)
            if uncertain or lost:
                g["incomplete"] = True
            for instant in instants.pop(l, ()):
                completed = instant.get("completed", l)
                _observe_time(book, instant.get("opened", l))
                _observe_time(book, completed)
                _credit(_rows(book, completed, tz), instant, True)
                g["tokens"] += max(0, instant.get("tokens") or 0)
                g["incomplete"] = True
        # Use the same calendar as the tariff, keeping the cutoff itself on
        # the sensor axis. Delayed readings must not recreate an erased day.
        deleted = l < limit and any(
            l < until and first <= current_date <= last for first, last, until in book["_deleted"]
        )
        if not deleted:
            if targets is None:
                targets = _dated_rows(book, current_date)
                row = book["days"][current_date]
                _begin_quality(row)
            estimated = (cpu.estimated and current["mode"] != "gpu") or (
                gpu.estimated and current["mode"] != "cpu"
            )
            if alternative is not None and (
                current_date != _day(alternative, tz) or rate != _tariff(current, alternative, tz)
            ):
                estimated = True
            no_cpu = cpu_part is None and current["mode"] != "gpu"
            no_gpu = gpu_part is None and current["mode"] != "cpu"
            missing = no_cpu or no_gpu
            if coverage_start < l and (no_cpu != lost_cpu or no_gpu != lost_gpu):
                _window_quality(
                    row, current["mode"], coverage_start, l, lost_cpu, lost_gpu, cpu, gpu, factor
                )
                coverage_start = l
            if r in coverage_edges:
                _window_quality(
                    row, current["mode"], coverage_start, r, no_cpu, no_gpu, cpu, gpu, factor
                )
                coverage_start = r
            else:
                lost_cpu, lost_gpu = no_cpu, no_gpu
            if missing:
                reason = "both" if no_cpu and no_gpu else "cpu" if no_cpu else "gpu"
                _gap(book["days"][current_date], l, r, seconds, reason)
            for s in targets:
                _charge(
                    s, cpu_part, gpu_part, seconds, current, rate, signature, estimated, missing
                )
                if uncertain or lost:
                    s["partialTokens"] = True
            if active:
                charge = _charge(
                    g, cpu_part, gpu_part, seconds, current, rate, signature, estimated, missing
                )
                g["genSeconds"] += seconds
                if charge is None:
                    g["incomplete"] = True
                else:
                    g["genCost"] += charge
        else:
            coverage_start = r
            if active:
                g["incomplete"] = True
        finishing = ends.get(r, ())
        credited = None
        for q in finishing:
            active.remove(id(q))
            if not q["done"] or q["end"] > r:
                carry.add(q.get("id"))
                if not q["done"]:
                    _observe_time(book, r)
                continue
            tokens = max(0, q.get("tokens") or 0)
            if not tokens:
                g["incomplete"] = True
            g["tokens"] += tokens
            completed = q.get("completed", r)
            _observe_time(book, completed)
            date = current_date if completed // 60000 == minute[0] else _day(completed, tz)
            credited = targets if targets and date == current_date else _dated_rows(book, date)
            _credit(credited, q, g["incomplete"])
            if book.get("groupDay") != date:
                book.update(groupDay = date, groupDayTokens = 0)
            book["groupDayTokens"] += tokens
        if credited and not active and not carry:
            _close(book, r, tz, date, credited)
        l = r
    for entries in instants.values():
        for q in entries:
            _unpriced(book, q, tz)
    book.update(last = right, pending = bool(carry), running = sorted(x for x in carry if x))


def record(
    book,
    plan,
    a,
    z,
    session,
    requests,
    uncertain = False,
    edits = (),
    tz = None,
    finalize = False,
    host_observations = (),
):
    """Consume one pair of observations and one delta of request completions.

    Active requests must be repeated until a terminal event arrives. Edits contain
    the prior plan and the epoch ms at which the new one took effect. On shutdown
    or explicit disable use finalize to close uncovered tails without extrapolation.
    """
    t, u = a["t"], z["t"]
    dt = u - t
    elapsed = (
        z["mono"] - a["mono"] if z.get("mono") is not None and a.get("mono") is not None else dt
    )
    book["_dirty"] = set()
    if elapsed <= 0 and not finalize:
        return
    if book.get("session") != session or book.get("paused"):
        if book.get("session") != session:
            book.pop("_deletedMono", None)
        if t < book["last"] and book.get("_deleted"):
            # Resume on a new cursor after a backward clock correction.
            # Keep rejecting pre-resume callbacks and previously seen IDs.
            book["_deleted"] = [
                (first, last, min(t, until)) for first, last, until in book["_deleted"]
            ]
        book.pop("_tail", None)
        book.pop("_quotes", None)
        book.pop("_cpuHistory", None)
        book.pop("_gpuHistory", None)
        book.pop("_activeStarts", None)
        book.update(session = session, pending = False, paused = False, running = [], last = t)
    elif not finalize and t < u <= book.get("_tail", {}).get("at", book["last"]):
        # A repeated snapshot must not overwrite an unsettled sensor tail,
        # its edits or the completions held until the delayed reading arrives.
        return
    tail = book.pop("_tail", {})
    if a.get("gpuSet") != z.get("gpuSet"):
        book.pop("_gpuHistory", None)
    if tail.get("at") != t:
        tail = {}
    jump = dt <= 0 or elapsed <= 0 or abs(dt - elapsed) > 1000
    if jump and u < t:
        book.pop("_deleted", None)
        book.pop("_span", None)
        book.pop("_quotes", None)
        book["end"] = book["start"] = 0
        book["generation"] = empty_sum()
    left = book["last"] if tail else max(t, book["last"])
    gap = jump or dt > _MAX_GAP or elapsed > _MAX_GAP
    events = [*tail.get("requests", ()), *requests]
    # The same running request may be observed on both sides of a clock
    # adjustment while a sensor still holds its initial interval open.
    # Preserve the projection made on the request's original poll.
    starts = book.pop("_activeStarts", {})
    if not gap:
        for i, q in enumerate(events):
            key = q.get("id")
            if key in starts:
                q = events[i] = dict(q, start = starts[key])
            if key and not q["done"] and not finalize:
                book.setdefault("_activeStarts", {})[key] = q["start"]
    # The collector normally queues completions arriving between hardware
    # and cursor reads. On shutdown or a wall-clock jump it cannot retry.
    for i, q in enumerate(events):
        if q["done"] and q["end"] > u:
            events[i] = dict(q, start = min(q["start"], u), end = u, partial = True)
    if gap:
        # A first poll delayed by sleep or a clock change may be the only
        # evidence of a history provider before it falls back to endpoints.
        # Remember the capability, never integrate across the gap.
        if not finalize and not book.get("_cpuHistory"):
            _sensor_trace(book, a, z, "cpuTrace", "_cpuHistory", 32)
        if not finalize and not book.get("_gpuHistory") and a.get("gpuSet") == z.get("gpuSet"):
            _sensor_trace(book, a, z, "gpuTrace", "_gpuHistory", 512)
        if book.get("pending"):
            book["generation"]["incomplete"] = True
        for q in _requests(book, events, tz, u, True):
            if q["done"]:
                _unpriced(book, q, tz)
        # Preserve the measured duration and date of each waiting poll.
        reason = "clock" if jump else "pause"
        for through, scale, _ in tail.get("weights", ()):
            if left < through:
                _missing(
                    book,
                    left,
                    through,
                    (through - left) * scale,
                    tz,
                    reason,
                    edits[0]["before"]["mode"] if edits else plan["mode"],
                    tail.get("edits", ()),
                )
                left = through
        _missing(book, t, u, elapsed, tz, reason, plan["mode"], edits)
        book.update(last = u, running = [], pending = False, paused = finalize)
        return
    edits = [*tail.get("edits", ()), *edits]
    weights = [*tail.get("weights", ()), (u, elapsed / dt, uncertain)]
    edges = list(tail.get("edges", ()))
    _minute_edges(a, z, requests, host_observations, edges)
    cpu, cpu_end, cpu_wait = _package(book, a, z, tail, finalize)
    gpu, gpu_end = _device(book, a, z, tail)
    for field, curve, through in (("cpu", cpu, cpu_end), ("gpu", gpu, gpu_end)):
        if field in tail.get("diagnostics", {}):
            _supplement(
                book,
                field,
                curve,
                tail["diagnostics"][field],
                min(left, through),
                weights,
                tz,
                edges,
            )
    need_cpu = plan["mode"] != "gpu" or any(e["before"]["mode"] != "gpu" for e in edits)
    need_gpu = plan["mode"] != "cpu" or any(e["before"]["mode"] != "cpu" for e in edits)
    end = max(left, min(cpu_end if need_cpu else u, gpu_end if need_gpu else u))
    if finalize:
        end = u
    events = _requests(book, events, tz, end, finalize)
    if end > left:
        _settle(
            book,
            plan,
            left,
            end,
            cpu,
            gpu,
            events,
            edits,
            weights,
            tz,
            (cpu_end, gpu_end),
            edges,
        )
    else:
        # Even with no new sensor timestamp, a late completion can fall
        # inside an already settled interval. It must still be credited.
        for q in events:
            if q["done"] and q["end"] <= left:
                _unpriced(book, q, tz)
    if finalize:
        if book.get("pending"):
            book["generation"]["incomplete"] = True
        book.update(pending = False, running = [], last = u, paused = True)
        return
    start = min(end, cpu_end, gpu_end)
    if start < u:
        extra = book["_tail"] = {
            "at": u,
            "cpu": cpu.tail(min(end, cpu_end)),
            "cpuWait": cpu_wait,
            "gpu": gpu.tail(min(end, gpu_end)),
            "gpuStart": min(end, gpu_end),
            "edits": [e for e in edits if e["at"] > end],
            "weights": [row for row in weights if row[0] > start],
            "edges": [edge for edge in edges if edge.end > start],
            "requests": [q for q in events if q["done"] and q["end"] > end],
            "diagnostics": {},
        }
        for field, curve, through in (("cpu", cpu, cpu_end), ("gpu", gpu, gpu_end)):
            if curve.estimates:
                extra[field + "Estimates"] = {
                    at: curve.estimates[at] for at, _ in extra[field] if at in curve.estimates
                }
            if through < end:
                extra["diagnostics"][field] = max(
                    tail.get("diagnostics", {}).get(field, left), through
                )
