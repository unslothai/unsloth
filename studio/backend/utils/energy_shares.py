# SPDX-License-Identifier: AGPL-3.0-only
"""Allocate the owner's measured host energy once, including idle and unknown time.

The monitor feed only lives in memory. Persist daily energy, price and unpriced kWh
per immutable ID, without request IDs, prompt contents or user names.
"""

import math
from collections import Counter, defaultdict

IDLE = ""
UNKNOWN = "\x01"


class HostWindows:
    def __init__(self):
        self.cursor = None
        self.windows = {}
        self.gaps = []
        self.discontinuous = set()

    def observe(self, monitor, point, previous):
        result = monitor.host_energy_snapshot(self.cursor)
        through = point["t"]
        rollback = previous is not None and through < previous["t"]
        if previous is None or rollback:
            self.windows.clear()
            self.gaps.clear()
            self.discontinuous.clear()
        observed = max(through, result.get("server_time", through / 1000) * 1000)
        if previous and (result["partial"] or not result["logging_enabled"] or self.cursor is None):
            self.gaps.append((previous["t"], through))
        self.cursor = result["cursor"]
        pending = {key for key, (_, end, _) in self.windows.items() if end == math.inf}
        for row in result["entries"]:
            end = row["finished_at"]
            key = row["id"]
            if rollback and end is not None and end * 1000 > observed:
                # The completion is from the old clock epoch. Do not book the
                # same work again when the new wall clock reaches its old time.
                continue
            if rollback and end is None and row["started_at"] * 1000 > observed:
                self.discontinuous.add(key)
            if key in self.discontinuous:
                if previous and through > previous["t"]:
                    self.gaps.append((previous["t"], through))
                if end is not None:
                    self.discontinuous.discard(key)
                continue
            self.windows[key] = (
                row["started_at"] * 1000,
                math.inf if end is None else end * 1000,
                row.get("account_id") or UNKNOWN,
            )
            pending.discard(key)
        if self.discontinuous:
            self.discontinuous.intersection_update(row["id"] for row in result["entries"])
        if pending and previous:
            self.gaps.append((previous["t"], through))
            for key in pending:
                start, _, account = self.windows[key]
                self.windows[key] = start, previous["t"], account

    def prune(self, through):
        self.windows = {key: w for key, w in self.windows.items() if w[1] > through}
        self.gaps = [(a, b) for a, b in self.gaps if b > through]

    def sweep(self, left, right, cuts):
        edges = defaultdict(Counter)

        def add(a, b, account):
            a, b = max(a, left), min(b, right)
            if a < b:
                edges[a][account] += 1
                edges[b][account] -= 1

        for a, b, account in self.windows.values():
            add(a, b, account)
        for a, b in self.gaps:
            add(a, b, UNKNOWN)
        cuts.update(edges)
        return _Sweep(edges)


def _add(target, account, energy, cost, unpriced):
    row = target.setdefault(account, [0.0, 0.0, 0.0])
    row[0] += energy
    row[1] += cost
    row[2] += unpriced


class _Sweep:
    """Integrate per-user shares by prefix differences, not an all-pairs loop."""

    def __init__(self, edges):
        self.edges = edges
        self.active = Counter()
        self.start = {}
        self.prefix = (0.0, 0.0, 0.0)
        self.rows = None

    def _close(self, account):
        a, b, c = self.start.pop(account)
        x, y, z = self.prefix
        if x > a:
            _add(self.rows, account, x - a, y - b, z - c)

    def finish(self):
        for account in list(self.start):
            self._close(account)

    def advance(self, time, rows):
        if self.rows is not rows:
            self.finish()
            self.rows = rows
            self.start = dict.fromkeys(self.active, self.prefix)
        for account, delta in self.edges.get(time, {}).items():
            if not delta:
                continue
            if account not in self.active:
                self.start[account] = self.prefix
            self.active[account] += delta
            if not self.active[account]:
                self._close(account)
                del self.active[account]

    def charge(self, energy, cost, unpriced):
        if not energy:
            return
        if UNKNOWN in self.active or not self.active:
            _add(self.rows, UNKNOWN if self.active else IDLE, energy, cost, unpriced)
        else:
            count = len(self.active)
            x, y, z = self.prefix
            self.prefix = x + energy / count, y + cost / count, z + unpriced / count


def report(book, today, total, cache, people, currency):
    # Historical rows are immutable between archive edits and late corrections.
    if "shares" not in cache:
        past = cache["shares"] = {}
        for day, row in book["days"].items():
            if day != today:
                for key, values in row.get("split", {}).items():
                    _add(past, key, *values)
    amounts = {key: list(v) for key, v in cache["shares"].items()}
    for key, values in book["days"].get(today, {}).get("split", {}).items():
        _add(amounts, key, *values)
    return dict(
        currency = currency,
        rows = public_rows(amounts, people),
        **{k: total[k] for k in ("kwh", "cost", "missing", "unpriced")},
    )


def public_rows(amounts, people):
    """Resolve labels at read time. Never expose an ID or a former account name."""
    rows = []
    retired = {}
    for key, (kwh, cost, unpriced) in sorted(amounts.items()):
        label = ""
        if key == IDLE:
            kind = "idle"
        elif key == UNKNOWN:
            kind = "unknown"
        elif key in people:
            kind, label = "user", people[key][0]
        else:
            _add(retired, "retired", kwh, cost, unpriced)
            continue
        rows.append(dict(kind = kind, label = label, kwh = kwh, cost = cost, unpriced = unpriced))
    if retired:
        kwh, cost, unpriced = retired["retired"]
        rows.append(dict(kind = "retired", label = "", kwh = kwh, cost = cost, unpriced = unpriced))
    return rows
