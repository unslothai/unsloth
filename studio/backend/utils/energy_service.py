# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""One writer per Studio data directory. Reads never advance the meter."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import threading
import time
import uuid
from collections import ChainMap
from copy import copy, deepcopy
from dataclasses import dataclass, field
from datetime import date, timedelta

from storage.sqlite_gate import is_busy_error
from utils import energy_usage
from utils.account_context import OWNER_ACCOUNT_ID, AccountContext, run_as
from utils.energy_math import (
    _CPU_MAX_STEP,
    _day,
    _tariff,
    _trace,
    empty_sum,
    erase,
    new_book,
    record,
    request_window,
)
from utils.energy_store import (
    Conflict,
    DEFAULT_PLAN,
    LIVE,
    get_timezone,
    validate_import,
    validate_plan,
    validate_timezone,
)
from utils.gpu_power import device_identity

_log = logging.getLogger(__name__)


class MeterCurrency(ValueError):
    pass


def _now():
    return time.time_ns() // 1_000_000


def _watts(w):
    return w if type(w) in (float, int) and math.isfinite(w) and 0 <= w <= 100000 else None


def _finish_sample(point, read_cpu, read_trace):
    """Bound the final integral at shutdown, even if a sensor publishes later."""
    end = point["t"]
    stamp, watts = point.get("cpuStamp"), point.get("cpu")
    want_cpu = watts is not None and stamp is not None and 0 < end - stamp <= 2400
    trace = point.get("gpuTrace")
    want_gpu = bool(trace and 0 < end - trace[-1][0] <= 500)
    start = time.monotonic()
    # LHM publishes every two seconds, NVML is drained every 250 ms. Never
    # extrapolate unavailable power or delay shutdown indefinitely on a failed sensor.
    while want_cpu or want_gpu:
        elapsed = time.monotonic() - start
        if elapsed >= 2.4 or (not want_cpu and elapsed >= 0.5):
            break
        time.sleep(0.05)
        if want_gpu and elapsed < 0.5:
            try:
                newer = read_trace()
                if newer and newer[-1][0] >= end:
                    through = next(i for i, row in enumerate(newer) if row[0] >= end)
                    if newer[through][0] - end <= 500:
                        point["gpuTrace"] = newer[: through + 1]
                    want_gpu = False
            except Exception:
                want_gpu = False
        if want_cpu:
            try:
                cpu = read_cpu(history = True)
                ts, power = cpu.get("sampled_at_ms"), _watts(cpu.get("power_draw_w"))
            except Exception:
                want_cpu = False
                continue
            if ts is None or power is None or ts < stamp or ts - stamp > 3000:
                want_cpu = False
                continue
            if ts < end:
                if ts > stamp:
                    stamp, watts = ts, power
                    point.update(cpuStamp = stamp, cpu = watts, cpuTrace = cpu.get("power_history", []))
                continue
            # Interpolate between actual publications either side of the
            # cutoff. Include the old endpoint if it was itself a new knot.
            prefix = [(t, w) for t, w in point["cpuTrace"] if t < stamp]
            point.update(
                cpuStamp = end,
                cpu = watts + (power - watts) * (end - stamp) / (ts - stamp),
                cpuTrace = [*prefix, (stamp, watts)],
            )
            want_cpu = False


def hardware_sample(
    read_gpus,
    read_cpu = None,
    read_trace = None,
    *,
    settle = False,
):
    """Use the same physical sensors as /system without polling the HTTP API."""
    if read_cpu is None:
        # A GPU-only installation may have no package telemetry provider.
        try:
            from routes.system_live import cpu_telemetry as read_cpu
        except ImportError:
            pass
    if read_trace is None:
        from utils.gpu_power import history as read_trace
    gpu, cpu, trace = {}, {}, []
    gpu_stamp = None
    try:
        main, fallback = read_gpus()
        gpu = main if main.get("available") else fallback or {}
        gpu_stamp = gpu.get("power_sampled_at_ms", main.get("power_sampled_at_ms"))
        trace = read_trace(gpu)
    except Exception:
        _log.debug("Electricity GPU sample unavailable", exc_info = True)
    try:
        if read_cpu is not None:
            cpu = read_cpu(history = True)
    except Exception:
        _log.debug("Electricity CPU sample unavailable", exc_info = True)
    devices = gpu.get("devices") or [] if gpu.get("available") else []
    draws = [_watts(device.get("power_draw_w")) for device in devices]
    keys = sorted(json.dumps(device_identity(dev)) for dev in devices)
    stamp = cpu.get("sampled_at_ms")
    wall_ms = time.time_ns() / 1_000_000
    mono_ns = time.monotonic_ns()
    point = dict(
        t = _now(),
        mono = mono_ns // 1_000_000,
        cpu = _watts(cpu.get("power_draw_w")),
        cpuStamp = stamp,
        cpuTrace = cpu.get("power_history", []),
        gpu = sum(draws) if draws and None not in draws else None,
        gpuStamp = gpu_stamp,
        gpuTrace = trace,
        gpuSet = json.dumps([gpu.get("backend"), gpu.get("backend_cuda_visible_devices"), keys]),
    )

    # Both a deletion and a final settlement need the exact instant before
    # waiting for a later publication. The stored sensor curve stays in integer ms.
    point["monoCutoff"] = mono_ns / 1_000_000
    point["cutoff"] = wall_ms if int(wall_ms) == point["t"] else point["t"]
    if settle:
        _finish_sample(point, read_cpu, lambda: read_trace(gpu))
    return point


def _final_rows(
    rows,
    sample,
    *,
    continuing = False,
):
    """Apply one cutoff to both feeds, including completions deferred by the last poll."""
    for row in rows:
        timed = row.get("started_monotonic") is not None and (
            row.get("finished_monotonic") is not None or row["finished_at"] is None
        )
        left, right = (
            ("started_monotonic", "finished_monotonic") if timed else ("started_at", "finished_at")
        )
        limit = sample["mono" if timed else "t"]
        cutoff = sample.get("monoCutoff" if timed else "cutoff", limit)
        end = row[right]
        if continuing and (end is None or end * 1000 > cutoff):
            # The next ledger still needs the actual start and completion.
            # The normal future queue carries every post-cutoff completion.
            yield row
            continue
        if row[left] * 1000 > cutoff:
            continue
        if end is not None and end * 1000 > cutoff:
            # Only the active prefix was observed. Never recover tokens after shutdown.
            row = dict(row, finished_at = None, finished_monotonic = None, completion_tokens = None)
        elif end is not None and end * 1000 > limit:
            row = dict(row, **{right: limit / 1000})
        if row[left] * 1000 > limit:
            row = dict(row, **{left: limit / 1000})
        yield row


def _buffered(point, mode):
    for sensor, gap, lag, limit in (("cpu", _CPU_MAX_STEP, 2400, 32), ("gpu", 500, 500, 512)):
        if point.get(sensor) is None:
            if mode != "both" and mode != sensor:
                continue
            return False
        trace = _trace(point.get(sensor + "Trace"), limit)
        if len(trace) < 2:
            return False
        end = point["t"]
        if end - trace[0][0] < 6500 or not 0 <= end - trace[-1][0] <= lag:
            return False
        if sensor == "cpu" and point.get("cpuStamp") != trace[-1][0]:
            return False
        if any(b[0] - a[0] > gap for a, b in zip(trace, trace[1:])):
            return False
    return True


def _add(target, part):
    if part.get("seconds") or part.get("missing"):
        source = part.get("meter", "?")
        target["meter"] = source if target.get("meter", source) == source else "*"
    for field in ("partialTokens", "incomplete", "estimated"):
        if part.get(field):
            target[field] = True
    for field in (
        "cpu",
        "gpu",
        "cost",
        "kwh",
        "seconds",
        "tokens",
        "genCost",
        "genSeconds",
        "genEstimated",
        "unpriced",
        "missing",
        "carriedTokens",
    ):
        target[field] = target.get(field, 0) + part.get(field, 0)
    target["pricedTokens"] += part.get("pricedTokens", 0 if part["incomplete"] else part["tokens"])


def _waiting_for_group(book, events, future):
    """Is there a newer group entirely beyond the settled sensor boundary?"""
    held = book.get("_tail", {}).get("requests", ())
    through = book["last"]
    # Completions are retained in the tail. The monitor repeats live requests.
    # Keep showing a partially measured group if the waiting requests overlap it.
    if not book.get("pending"):
        return bool(held or future) or any(not q["done"] for q in events)
    if not held and not future:
        return False
    windows = [(q["start"], q["end"]) for q in held]
    finishes = {row["id"]: row["projectedEnd"] for row in future}
    windows.extend((row["projectedStart"], finishes[row["id"]]) for row in future)
    windows.extend(
        (q["start"], math.inf) for q in events if not q["done"] and q["id"] not in finishes
    )
    for start, end in sorted(windows):
        if start >= through:
            return True
        through = max(through, end)
    return False


@dataclass
class _Meter:
    disk: dict
    point: dict | None = None
    cursor: str | None = None
    future: list = field(default_factory = list)
    dirty: set = field(default_factory = set)
    error: bool = False
    retry_write: bool = False
    busy: bool = False
    waiting: bool = False
    cache: dict = field(default_factory = dict)
    archives: list | None = None
    config: str = field(default_factory = lambda: uuid.uuid4().hex)
    host: energy_usage.HostUsage | None = None
    retiring: bool = False
    quiet: int = 0
    last_commit: float = 0.0

    def committed(self, saved_at, commit, monotonic):
        # Expose an attempt only after the outer SQLite transaction succeeded.
        self.disk["history"]["_savedAt"] = saved_at
        self.disk["history"]["_commit"] = commit
        self.last_commit = monotonic
        self.dirty.clear()
        self.error = self.retry_write = False

    def totals(self, today, session):
        # Exclude today from the cache. Most ticks only touch this one day.
        book = self.disk["history"]
        if self.cache.get("day") != today:
            totals = {k: empty_sum() for k in ("Session", "Month", "All time")}
            local = date.fromisoformat(today)
            yesterday = (local - timedelta(days = 1)).isoformat()
            previous_month = (local.replace(day = 1) - timedelta(days = 1)).isoformat()[:7]
            month_before = None
            for key, row in book["days"].items():
                if key == today:
                    continue
                _add(totals["All time"], row["sum"])
                if key[:7] == today[:7]:
                    _add(totals["Month"], row["sum"])
                elif key[:7] == previous_month:
                    if month_before is None:
                        month_before = empty_sum()
                    _add(month_before, row["sum"])
                if row["session"] == session:
                    _add(totals["Session"], row["run"])
            self.cache = dict(
                day = today,
                totals = totals,
                yesterday = yesterday,
                previousMonth = previous_month,
                monthBefore = month_before,
            )
        out = {k: dict(s) for k, s in self.cache["totals"].items()}
        current = book["days"].get(today)
        if current:
            _add(out["All time"], current["sum"])
            _add(out["Month"], current["sum"])
            if current["session"] == session:
                _add(out["Session"], current["run"])
        out["Today"] = current["sum"] if current else empty_sum()
        out["Generation"] = book["generation"]
        return out


class EnergyService:
    def __init__(
        self,
        store,
        monitor,
        sampler,
        *,
        now = _now,
        interval = 3.0,
        loop = None,
        final_sampler = None,
        directory = None,
    ):
        self.store, self.monitor, self.sampler = store, monitor, sampler
        self.now, self.interval = now, interval
        self.monotonic = time.monotonic
        self.final_sampler = final_sampler or sampler
        self.session = uuid.uuid4().hex
        self.lock = threading.RLock()
        # Bound concurrent cold reads without keeping a lock for every account.
        self._read_locks = tuple(threading.Lock() for _ in range(8))
        self.meters = {}
        self.closed = threading.Event()
        self.wakeup = threading.Event()
        self.thread = threading.Thread(target = self._run, name = "studio-energy", daemon = True)
        self.lease = None
        self.unclean = False
        self.unsettled_at_stop = set()
        self.loop = loop
        self.active = set(store.active())
        self.settling = set()
        self.directory = directory
        self.people = directory() if directory else {}
        if self.directory:
            self.active.intersection_update({(OWNER_ACCOUNT_ID, LIVE)})

    def _owner_only(self, scope):
        return self.directory is not None and scope[0] != OWNER_ACCOUNT_ID

    def _identity(self, scope):
        # The reserved alias cannot be a username. Never create a new ledger
        # on rename, or grant access to the next owner of a reused name.
        return (scope[0], LIVE) if self.directory else scope

    def start(self):
        # A sibling Desktop/web backend must not charge the same SQLite archive.
        handle = self.store.path.with_suffix(".lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.lock:
                # Another writer may have changed settings between construction
                # and the handover. Never start from a pre-lease snapshot.
                interrupted = self.store.recover_session()
                self.active = set(self.store.active())
                self.meters = {}
                if self.directory:
                    self.people = self.directory()
                    self.active = self.store.open_ledgers(self.people)
                    self.active.intersection_update({(OWNER_ACCOUNT_ID, LIVE)})
                self.unclean = interrupted and bool(self.active)
                if self.active:
                    self.store.mark_session()
                else:
                    self.store.pending.unlink(missing_ok = True)
                self.lease = handle
                self.thread.start()
        except BaseException:
            handle.close()
            raise

    def stop(self):
        self.closed.set()
        self.wakeup.set()
        if self.thread.is_alive():
            # The lifespan calls stop off the event loop. Wait for the final
            # bounded sensor read, database retries and release of the lease.
            self.thread.join()

    def _can_idle(self):
        # The background readers keep recording at full speed. Only halve
        # settlement and SQLite writes where the next poll can reconstruct
        # the entire interval, with margin for a delayed scheduler.
        with self.lock:
            if len(self.active) != 1 or self.settling:
                return False
            meter = self.meters.get(next(iter(self.active)))
            if not meter or meter.error or meter.quiet < 2 or not meter.point:
                return False
            if not 0 <= self.now() - meter.point["t"] <= 1000:
                return False
            return _buffered(meter.point, meter.disk["plan"]["mode"])

    def _run(self):
        arm = getattr(self.monitor, "arm_energy_idle", None) if self.interval == 3 else None
        watching = False
        try:
            with self.lock:
                # Loading may pause a damaged tariff and remove its active scope.
                for scope in tuple(self.active):
                    try:
                        meter = self._get(scope)
                        if scope in self.active and meter.point is None:
                            self._subscribe(scope, meter)
                    except Exception as exc:
                        _log.warning("Pending electricity subscription (%s)", type(exc).__name__)
            while not self.closed.is_set():
                # Arm before taking the snapshot. A request racing the read
                # or commit will cancel the extension, even if it already ended.
                idle = False
                if arm and self.active:
                    idle = arm(self.wakeup)
                    watching = True
                elif watching:
                    self.monitor.release_energy_idle(self.wakeup)
                    watching = False
                start = time.monotonic()
                self.tick()
                extend = idle and self._can_idle()
                self.closed.wait(
                    max(
                        0.25 if self.interval >= 1 else 0.005,
                        self.interval - (time.monotonic() - start),
                    )
                )
                # Bursts never take extra samples inside the normal interval.
                if extend and not self.closed.is_set():
                    self.wakeup.wait(max(0, self.interval * 2 - (time.monotonic() - start)))
            # A failed last observation must not discard a valid, uncommitted
            # batch. Keep the pre-settlement snapshot only on a write failure.
            prior = {}
            with self.lock:
                for scope, meter in self.meters.items():
                    if scope in self.active and meter.retry_write:
                        try:
                            prior[scope] = self._checkpoint(scope, meter)
                        except Exception as exc:
                            _log.warning(
                                "Pending electricity snapshot unavailable (%s)", type(exc).__name__
                            )
            self.tick(finalize = True)
            failed = [
                (scope, meter.disk, meter.dirty, meter.retiring)
                for scope, meter in self.meters.items()
                if scope in self.active and meter.error and scope not in self.unsettled_at_stop
            ]
            failed.extend(prior[key] for key in self.unsettled_at_stop if key in prior)
            try:
                if failed:
                    self.store.defer(failed, int(self.now()), bool(self.unsettled_at_stop))
                elif not self.unsettled_at_stop:
                    self.store.pending.unlink(missing_ok = True)
            except (OSError, ValueError, TypeError, OverflowError, sqlite3.Error, Conflict) as exc:
                # The existing marker remains armed even when the disk is full.
                _log.warning("Final electricity checkpoint unavailable (%s)", type(exc).__name__)
        finally:
            self.closed.set()
            if watching:
                self.monitor.release_energy_idle(self.wakeup)
            self.lease.close()

    def _load(self, scope):
        disk = self.store.load(scope, recover = True, lazy = True)
        if disk is None:
            disk = dict(
                plan = deepcopy(DEFAULT_PLAN), timezone = "local", revision = 0, history = new_book()
            )
        if disk.get("damagedPlan"):
            self.active.discard(scope)
        if self._owner_only(scope):
            # Preserve old managed ledgers and rates without starting a second meter.
            disk["plan"]["enabled"] = False
        # Commit any recovered dates at the next checkpoint.
        return _Meter(
            disk, dirty = disk["history"].pop("_dirty", set()), last_commit = self.monotonic()
        )

    def _get(self, scope):
        if scope not in self.meters:
            self.meters[scope] = self._load(scope)
        return self.meters[scope]

    def _warm_inactive(self, scope):
        # A legacy managed ledger cannot be advanced by the sampler. Load its
        # multi-year history outside the sampling lock, then publish only if
        # no edit, deletion or writer handover has superseded this read.
        with self.lock:
            if scope in self.meters:
                return
        with self._read_locks[hash(scope) % len(self._read_locks)]:
            with self.lock:
                meters = self.meters
                if scope in meters:
                    return
            meter = self._load(scope)
            meter.archives = self.store.archives(scope[0])
            meter.totals(_day(self.now(), get_timezone(meter.disk["timezone"])), self.session)
            with self.lock:
                if meters is self.meters:
                    meters.setdefault(scope, meter)

    def _subscribe(self, scope, meter):
        # Subscribe before reading the hardware. A short completion can arrive
        # between taking the first sensor timestamp and reading the cursor.
        if not hasattr(self.monitor, "account_energy_snapshot"):
            return
        name = self.people.get(scope[0], scope[1:])[0]
        start = run_as(AccountContext(scope[0], name), self.monitor.account_energy_snapshot, name)
        meter.cursor = start["cursor"]
        if (
            scope[0] == OWNER_ACCOUNT_ID
            and self.directory
            and hasattr(self.monitor, "host_energy_snapshot")
        ):
            meter.host = energy_usage.HostUsage()
            meter.host.cursor = self.monitor.host_energy_snapshot()["cursor"]

    def _advance(
        self,
        scope,
        meter,
        sample,
        finalize = False,
        edits = (),
        continuing = False,
    ):
        previous = meter.point
        if previous and sample["mono"] <= previous["mono"] and not finalize:
            # A settings save can coincide with the last poll. Keep its old
            # price for any unsettled prefix, without taking a second reading.
            if edits:
                book = meter.disk["history"]
                tail = book.get("_tail")
                if tail and tail["at"] > book["last"]:
                    changes = tail["edits"]
                    if not changes or changes[-1]["at"] < previous["t"]:
                        changes.append(dict(at = previous["t"], before = edits[0]["before"]))
            return
        name = self.people.get(scope[0], scope[1:])[0]
        reader = getattr(self.monitor, "account_energy_snapshot", self.monitor.energy_snapshot)
        snapshot = run_as(AccountContext(scope[0], name), reader, name, meter.cursor)
        cursor = snapshot["cursor"]
        host_snapshot = None
        host = meter.host
        if (
            scope[0] == OWNER_ACCOUNT_ID
            and self.directory
            and hasattr(self.monitor, "host_energy_snapshot")
        ):
            # observe replaces running/future but appends to these two collections.
            # Keep both cursors intact if either ledger fails to advance.
            host = copy(host) if host is not None else energy_usage.HostUsage()
            host.clock = host.clock.copy()
            host.recent = host.recent.copy()
            host_snapshot = self.monitor.host_energy_snapshot(host.cursor)
        if self.loop and not self.loop.is_closed() and snapshot["logging_enabled"]:
            self.loop.call_soon_threadsafe(self.monitor.schedule_energy_expiry, self.loop)
        uncertain = snapshot["partial"] or not snapshot["logging_enabled"] or meter.cursor is None
        events, future = [], []
        busy = False
        rows = [*meter.future, *snapshot["entries"]]
        if finalize or continuing:
            rows = _final_rows(rows, sample, continuing = continuing)
            if host_snapshot is not None:
                host_rows = [*host.future, *host_snapshot["entries"]]
                host.future = []
                host_snapshot = dict(
                    host_snapshot,
                    entries = list(_final_rows(host_rows, sample, continuing = continuing)),
                )
        for row in rows:
            start, end = request_window(row, previous, sample)
            done = end is not None
            if done and end > sample["t"] and end <= max(sample["t"] + 1000, self.now()):
                # The terminal callback arrived between reading the sensor and taking the cursor.
                # Recovery also needs the projected edges if the wall clock moved
                # between the sample and cursor. Neither timestamp is persisted.
                future.append(dict(row, projectedStart = start, projectedEnd = end))
                done = False
            if start > sample["t"] and not done:
                continue
            busy |= not done
            events.append(
                dict(
                    id = row["id"],
                    start = start,
                    end = end if done else sample["t"],
                    opened = row["started_at"] * 1000,
                    completed = row["finished_at"] * 1000 if done else None,
                    finished_monotonic = row.get("finished_monotonic") if done else None,
                    done = done,
                    tokens = (row["completion_tokens"] or 0) if done else 0,
                    partial = done
                    and (
                        row["status"] != "completed"
                        or row["completion_tokens"] is None
                        or bool(row.get("partial_tokens"))
                    ),
                )
            )
        disk = meter.disk
        book = disk["history"]
        tz = get_timezone(disk["timezone"])
        if previous:
            # One lazy read can fail after another day has already settled.
            # Stage only writable rows and mutable counters, never walk or copy
            # the full day index. Sensor tails and previous windows are read-only.
            days = book["days"]
            updates = {}
            book = dict(book, days = ChainMap(updates, days), _sharedDays = days)
            for key in ("generation", "_seen", "_quotes"):
                if key in book:
                    book[key] = book[key].copy()
            # Account events include completions held past the previous
            # hardware sample. Use the same anchors for all users' tariffs.
            observations = host_snapshot["entries"] if host_snapshot else ()
            if host_snapshot and host.future:
                observations = [*host.future, *observations]
            record(
                book,
                disk["plan"],
                previous,
                sample,
                self.session,
                events,
                uncertain = uncertain,
                tz = tz,
                finalize = finalize,
                edits = edits,
                host_observations = observations,
            )
        if host_snapshot is not None:
            host.observe(host_snapshot, book, sample, previous, tz)
        waiting = not finalize and _waiting_for_group(book, events, future)
        if previous:
            days.update(updates)
            book["days"] = days
            # An outer edit can still revoke a quote on another day after
            # this poll. Preserve its copy-on-write boundary until commit.
            if "_sharedDays" in disk["history"]:
                book["_sharedDays"] = disk["history"]["_sharedDays"]
            else:
                del book["_sharedDays"]
            disk["history"] = book
            meter.dirty.update(book["_dirty"])
            if any(k != meter.cache.get("day") for k in book["_dirty"]):
                meter.cache = {}
        meter.host = host
        meter.waiting = waiting
        quiet = (
            previous is not None
            and not uncertain
            and not events
            and not future
            and not meter.waiting
            and not finalize
            and not (host_snapshot and (host_snapshot["entries"] or host_snapshot["partial"]))
            and not (meter.host and (meter.host.running or meter.host.future))
        )
        meter.quiet = min(2, meter.quiet + 1) if quiet else 0
        meter.point, meter.cursor, meter.busy, meter.future = (
            sample,
            cursor,
            busy,
            future if not finalize or continuing else [],
        )

    def _checkpoint(self, scope, meter):
        # Keep a shallow day index and detach the small mutable sensor and
        # cursor state before the final poll. Never clone the entire archive.
        disk = self._pending_disk(meter, meter.disk)
        days = disk["history"]["days"]
        frozen = deepcopy(disk, {id(days): days.copy()})
        # The next _dated_rows write detaches any shared day it touches.
        meter.disk["history"]["_sharedDays"] = frozen["history"]["days"]
        return scope, frozen, meter.dirty.copy(), meter.retiring

    def _pending_disk(self, meter, disk):
        if meter.future:
            disk = {**disk, "history": {**disk["history"], "_future": meter.future}}
        if meter.host and meter.host.future:
            usage = meter.host.checkpoint(
                disk["history"], meter.point, get_timezone(disk["timezone"])
            )
            disk = {**disk, "history": {**disk["history"], "_host_pending": usage}}
        return disk

    def _save(
        self,
        scope,
        meter,
        expected,
        replace = False,
        dates = None,
        connection = None,
        archive = None,
    ):
        disk = meter.disk
        if not replace:
            book = disk["history"]
            days = {k: book["days"][k] for k in meter.dirty if k in book["days"]}
            disk = {**disk, "history": {**book, "days": days}}
        disk = self._pending_disk(meter, disk)
        saved_at = int(self.now())
        commit = uuid.uuid4().hex
        self.store.save(
            scope,
            disk,
            expected,
            replace_days = replace,
            delete_range = dates,
            connection = connection,
            archive = archive,
            saved_at = saved_at,
            commit = commit,
        )
        if connection is None:
            meter.committed(saved_at, commit, self.monotonic())
        return saved_at, commit

    def _sample(self, finalize = False):
        try:
            return self.final_sampler() if finalize else self.sampler()
        except Exception:
            _log.warning("Electricity sensors unavailable")
            return dict(t = self.now(), mono = time.monotonic_ns() // 1000000, gpu = None, cpu = None)

    def _flush(self, batch):
        # Keep each user's checkpoint atomic and isolate validation failures.
        # Clear dirty flags only after COMMIT, including on transient disk errors.
        successful = []
        with self.store.batch() as conn:
            for scope, meter in batch:
                conn.execute("SAVEPOINT meter")
                try:
                    expected = meter.disk["revision"] - int(meter.retiring)
                    saved_at, commit = self._save(scope, meter, expected, connection = conn)
                except (ValueError, TypeError, Conflict, sqlite3.IntegrityError) as exc:
                    conn.execute("ROLLBACK TO meter")
                    meter.error = True
                    # A storage constraint can reject a valid delta. Preserve it for
                    # shutdown recovery if the final sensor/API read also fails.
                    meter.retry_write = isinstance(exc, sqlite3.IntegrityError)
                    _log.warning("Invalid electricity checkpoint (%s)", type(exc).__name__)
                else:
                    successful.append((scope, meter, saved_at, commit))
                finally:
                    conn.execute("RELEASE meter")
        for scope, meter, saved_at, commit in successful:
            meter.committed(saved_at, commit, self.monotonic())
            if meter.retiring:
                self.active.discard(scope)
                meter.retiring = False

    def _refresh_accounts(self):
        if self.directory:
            people = self.directory()
            with self.lock:
                self.people = people

    def _retire(self, scope, meter, point):
        if meter.retiring:
            return
        self._advance(scope, meter, point, True)
        meter.disk["plan"]["enabled"] = False
        meter.disk["revision"] += 1
        meter.point, meter.cursor, meter.future = None, None, []
        meter.busy = meter.waiting = False
        meter.retiring = True

    def retire_account(self, account_id):
        """Close a suspended account even if it is reactivated before the next tick."""
        scope = (account_id, LIVE)
        try:
            self._refresh_accounts()
            with self.lock:
                if self.closed.is_set() or scope not in self.active or scope in self.settling:
                    return
                meter = self._get(scope)
                if scope not in self.active:
                    return
                self._retire(scope, meter, self._sample())
                self._flush([(scope, meter)])
        except Exception as exc:
            # Account cancellation must still succeed. Retry the checkpoint on tick.
            with self.lock:
                if scope in self.meters:
                    self.meters[scope].error = True
            _log.warning("Pending electricity retirement (%s)", type(exc).__name__)

    def tick(self, finalize = False):
        with self.lock:
            targets = list(self.active)
        if not targets:
            return
        try:
            self._refresh_accounts()
        except Exception as exc:
            # An unavailable auth database must never look like mass deletion.
            _log.warning("Unable to refresh electricity accounts (%s)", type(exc).__name__)
        point = self._sample(finalize)
        blocked = False
        for offset in range(0, len(targets), 32):
            with self.lock:
                batch = []
                for scope in targets[offset : offset + 32]:
                    if scope not in self.active or (not finalize and scope in self.settling):
                        continue
                    try:
                        meter = self._get(scope)
                        if meter.disk.get("damagedPlan"):
                            continue
                        retired = self.directory and not self.people.get(scope[0], ("", False))[1]
                        if meter.retiring or retired:
                            # Keep the entire ledger but never charge again after retirement.
                            self._retire(scope, meter, point)
                            batch.append((scope, meter))
                            continue
                        self._advance(scope, meter, point, finalize)
                        book = meter.disk["history"]
                        unsettled = book.get("_tail", {}).get("at", 0) > book["last"]
                        if (
                            meter.dirty
                            or meter.error
                            or finalize
                            or unsettled
                            or meter.future
                            or (meter.host and meter.host.future)
                        ):
                            batch.append((scope, meter))
                    except Exception as exc:
                        if finalize:
                            self.unsettled_at_stop.add(scope)
                        meter = self.meters.get(scope)
                        if meter:
                            meter.error = True
                        _log.warning("Unable to advance electricity (%s)", type(exc).__name__)
                if not batch:
                    continue
                if not blocked:
                    try:
                        try:
                            self._flush(batch)
                        except (OSError, sqlite3.OperationalError):
                            if not finalize:
                                raise
                            self._flush(batch)
                        continue
                    except Exception as exc:
                        blocked = isinstance(exc, sqlite3.OperationalError) and is_busy_error(exc)
                        _log.warning("Unable to commit electricity batch (%s)", type(exc).__name__)
                for _, meter in batch:
                    meter.error = meter.retry_write = True

    def _editable(
        self,
        scope,
        expected,
        settling = False,
    ):
        if self.closed.is_set():
            raise RuntimeError("Electricity service stopped")
        if type(expected) is not int or expected < 0:
            raise ValueError("Invalid revision")
        prev = self._get(scope)
        if (
            prev.retiring
            or expected != prev.disk["revision"]
            or (scope in self.settling and not settling)
        ):
            raise Conflict("Electricity settings changed")
        return prev

    def _edit(
        self,
        scope,
        expected,
        *,
        imported = None,
        plan = None,
        timezone = None,
        dates = None,
        boundary = None,
        archive = False,
    ):
        with self.lock:
            prev = self._editable(scope, expected, settling = boundary is not None)
            disk = prev.disk
            old = disk["plan"]
            if disk.get("damagedPlan") and plan is None and dates is None:
                raise ValueError("Repair the electricity settings first")
            # Copy only for explicit edits, never on a three-second tick. Leave the live
            # checkpoint and cursor intact if committing the proposed change fails.
            if imported:
                meter = _Meter(imported)
            else:
                # Erasure also detaches affected midnight groups in erase().
                # Leave the live rows intact until the transaction commits.
                days = prev.disk["history"]["days"]
                meter = deepcopy(prev, {id(days): days.copy(), id(prev.cache): {}})
                meter.disk["history"]["_sharedDays"] = days
            disk = meter.disk
            if old["enabled"]:
                point = boundary if boundary is not None else self._sample()
                if plan is not None and boundary is None:
                    # Keep open request groups and delayed sensor curves intact through rate edits.
                    disk["plan"] = plan
                    self._advance(scope, meter, point, edits = [dict(at = point["t"], before = old)])
                else:
                    self._advance(
                        scope,
                        meter,
                        point,
                        finalize = boundary is not None,
                        continuing = dates is not None or bool(plan and plan["enabled"]),
                    )
            if dates:
                at = point.get("cutoff", point["t"]) if old["enabled"] else self.now()
                tz = get_timezone(disk["timezone"])
                mono = point.get("monoCutoff", point["mono"]) if old["enabled"] else None
                erase(disk["history"], *dates, at = at, tz = tz, mono = mono)
                if dates[0] <= _day(at, tz) <= dates[1]:
                    meter.waiting = bool(meter.future)
                meter.dirty.update(disk["history"]["_dirty"])
                meter.cache.clear()
            disk["history"].pop("_sharedDays", None)
            previous = None
            if imported and self.directory and disk["history"]["days"]:
                previous = disk.copy()
                disk["history"] = new_book()
            if plan is not None:
                different = old["currency"] != plan["currency"]
                if different or timezone != disk["timezone"]:
                    priced = any(row["sum"]["cost"] > 0 for row in disk["history"]["days"].values())
                    if different and priced and not archive:
                        raise MeterCurrency()
                    # Day buckets and user durations are already aggregated in the
                    # previous zone, even when electricity was free or unpriced.
                    if priced or (
                        (archive or timezone != disk["timezone"]) and disk["history"]["days"]
                    ):
                        previous = disk.copy()
                        disk["history"] = new_book()
                        disk["history"]["last"] = meter.point["t"] if meter.point else self.now()
                        if meter.host:
                            meter.host.reset(disk["history"]["last"])
                        meter.dirty.clear()
                        meter.archives = None
                    elif disk["history"].get("end"):
                        # Do not let an old, unpriced group be relabelled after
                        # a zone change or survive an erase under the new dates.
                        disk["history"].update(generation = empty_sum(), start = 0, end = 0)
                        disk["history"].pop("_span", None)
                disk.pop("damagedPlan", None)
                disk.update(plan = plan, timezone = timezone)
                meter.cache.clear()
            if disk["plan"]["enabled"]:
                if not old["enabled"]:
                    self._subscribe(scope, meter)
                    self._advance(scope, meter, self._sample())
            else:
                meter.point, meter.cursor, meter.future = None, None, []
                meter.busy = meter.waiting = False
                meter.host = None
            disk["revision"] = expected + 1
            if self.lease and not self.active and disk["plan"]["enabled"]:
                self.store.mark_session()
            self._save(
                scope, meter, expected, replace = imported is not None, dates = dates, archive = previous
            )
            meter.quiet = 0
            self.wakeup.set()
            self.meters[scope] = meter
            if disk["plan"]["enabled"]:
                self.active.add(scope)
            else:
                self.active.discard(scope)
        return self._after_write(scope)

    def configure(
        self,
        scope,
        plan,
        timezone,
        expected,
        archive = False,
    ):
        scope = self._identity(scope)
        if type(archive) is not bool:
            raise ValueError("Invalid archive option")
        plan = validate_plan(plan)
        if plan["enabled"] and self._owner_only(scope):
            raise PermissionError("Only the owner can enable host metering")
        timezone = validate_timezone(timezone)
        if self.directory:
            self._refresh_accounts()
            if plan["enabled"] and not self.people.get(scope[0], ("", False))[1]:
                raise Conflict("Inactive account")
        with self.lock:
            disk = self._editable(scope, expected).disk
            old = disk["plan"]
            if (
                not archive
                and old["currency"] != plan["currency"]
                and any(row["sum"]["cost"] > 0 for row in disk["history"]["days"].values())
            ):
                raise MeterCurrency()
            settle = old["enabled"] and (
                not plan["enabled"]
                or disk["timezone"] != timezone
                or plan["currency"] != old["currency"]
            )
            if settle:
                # A regular tick cannot charge past the cutoff during the final sensor wait.
                self.settling.add(scope)
        if not settle:
            return self._edit(scope, expected, plan = plan, timezone = timezone, archive = archive)
        try:
            return self._edit(
                scope,
                expected,
                plan = plan,
                timezone = timezone,
                archive = archive,
                boundary = self._sample(finalize = True),
            )
        finally:
            with self.lock:
                self.settling.discard(scope)

    def migrate(self, scope, disk):
        if self._owner_only(scope):
            raise PermissionError("Only the owner can import a desktop archive")
        return self._edit(self._identity(scope), 0, imported = validate_import(disk))

    def delete(self, scope, first, last, expected):
        for key in (first, last):
            if (
                not isinstance(key, str)
                or len(key) != 10
                or (key != "0000-01-01" and date.fromisoformat(key).isoformat() != key)
            ):
                raise ValueError("Invalid date")
        return self._edit(self._identity(scope), expected, dates = (first, last))

    def delete_archive(self, scope, archive_id, first, last, expected):
        scope = self._identity(scope)
        if self.closed.is_set():
            raise RuntimeError("Electricity service stopped")
        # A cold archive scan can take longer than a sampling interval. Hold
        # neither the sampler lock nor the SQLite writer during that scan.
        commit = self.store.prepare_archive_delete(scope[0], archive_id, first, last, expected)
        with self.lock:
            if self.closed.is_set():
                raise RuntimeError("Electricity service stopped")
            with self.store.batch() as db:
                commit(db)
            meter = self._get(scope)
            meter.archives = None
            meter.config = uuid.uuid4().hex
        return self._after_write(scope)

    def gaps(self, scope, day, expected):
        """One day in the current owner ledger. Never send the whole history on a poll."""
        if not self.directory or scope[0] != OWNER_ACCOUNT_ID:
            raise PermissionError("Only the owner can inspect missing measurements")
        if not isinstance(day, str) or len(day) != 10 or date.fromisoformat(day).isoformat() != day:
            raise ValueError("Invalid date")
        with self.lock:
            disk = self._editable(self._identity(scope), expected).disk
            row = self.store.details(disk["history"]["days"].get(day, {}))
            summary = row.get("sum", {})
            report = dict(
                day = day,
                timezone = disk["timezone"],
                revision = disk["revision"],
                missing = summary.get("missing", 0),
                measured = summary.get("seconds", 0),
                estimated = bool(summary.get("estimated")),
                truncated = bool(row.get("gapsTruncated")),
                rows = [dict(gap) for gap in row.get("gaps", ())],
            )
            if quality := row.get("quality"):
                report.update(
                    quality = deepcopy(quality),
                    interpolations = sorted(
                        (dict(event) for event in row.get("interpolations", ())),
                        key = lambda event: event["start"],
                    ),
                    interpolationTruncated = bool(row.get("interpolationTruncated")),
                )
                # A cross-midnight quote can carry yesterday's estimate into
                # today's price. This report describes this date's sensors only.
                interpolated = any(
                    quality[name] and quality[name]["interpolated"] for name in ("cpu", "gpu")
                )
                report["estimated"] = interpolated or bool(
                    quality.get("partial") and report["estimated"]
                )
            return report

    def _usage_input(self, meter, today):
        # No labels in the cache. Read a private copy of the active day's usage
        # and share the closed rows until a late correction invalidates the cache.
        days = meter.disk["history"]["days"].copy()
        current = days.get(today)
        if current:
            days[today] = dict(current, usage = deepcopy(current.get("usage", {})))
        cache = {
            k: meter.cache[k].copy()
            for k in ("usage", "usageRanges", "usageMonths")
            if k in meter.cache
        }
        return meter, meter.cache, today, dict(days = days), cache

    def _usage_result(
        self,
        scope,
        args,
        period = "all",
        first = None,
        last = None,
    ):
        meter, original, today, book, cache = args

        def people():
            try:
                return self.directory() if book["days"] else {}
            except Exception as exc:
                raise RuntimeError("Account directory unavailable") from exc

        result = energy_usage.report(book, today, cache, people, period, first, last)
        with self.lock:
            if (
                self.meters.get(scope) is not meter
                or meter.cache is not original
                or _day(self.now(), get_timezone(meter.disk["timezone"])) != today
            ):
                # A deletion, ledger change or correction raced this report.
                raise Conflict("Electricity history changed")
            meter.cache.update(cache)
        return result

    def usage(self, scope, period, first, last, expected):
        if not self.directory or scope[0] != OWNER_ACCOUNT_ID:
            raise PermissionError("Only the owner can read host usage")
        scope = self._identity(scope)
        with self.lock:
            if self.closed.is_set():
                raise RuntimeError("Electricity service stopped")
            meter = self._get(scope) if expected is None else self._editable(scope, expected)
            disk = meter.disk
            today = _day(self.now(), get_timezone(disk["timezone"]))
            if meter.cache.get("day") != today:
                meter.totals(today, self.session)
            args = self._usage_input(meter, today)
        result = self._usage_result(scope, args, period, first, last)
        return dict(result, today = today, revision = disk["revision"], timezone = disk["timezone"])

    def _after_write(self, scope):
        # The write has committed. A rollover or a concurrent change during
        # report generation must never prompt the caller to repeat the write.
        try:
            return self.view(scope)
        except Conflict:
            try:
                return self.view(scope)
            except Conflict:
                return self.view(scope, skip_report = True)

    def view(
        self,
        scope,
        compact = None,
        *,
        skip_report = False,
    ):
        scope = self._identity(scope)
        if self._owner_only(scope):
            self._warm_inactive(scope)
        with self.lock:
            meter = self._get(scope)
            if meter.archives is None:
                meter.archives = self.store.archives(scope[0])
            disk = meter.disk
            now = self.now()
            tz = get_timezone(disk["timezone"])
            today = _day(now, tz)
            book = disk["history"]
            history = {
                key: book[key]
                for key in ("last", "generation", "start", "end", "pending", "session", "legacy")
                if key in book
            }
            history["days"] = {}
            if today in book["days"]:
                history["days"][today] = {
                    k: v for k, v in book["days"][today].items() if k in ("sum", "run", "session")
                }
            totals = meter.totals(today, self.session)
            host = {}
            usage = None
            if scope[0] == OWNER_ACCOUNT_ID and self.directory:
                # Age is relative to this process, so wall-clock corrections
                # and time spent offline cannot trigger a false write outage.
                yesterday = meter.cache["yesterday"]
                host["health"] = dict(
                    savedAt = book.get("_savedAt"),
                    delayed = disk["plan"]["enabled"]
                    and (meter.error or self.monotonic() - meter.last_commit >= 15),
                    yesterday = yesterday,
                    previousMonth = meter.cache["previousMonth"],
                    dayBefore = book["days"].get(yesterday, {}).get("sum"),
                    monthBefore = meter.cache["monthBefore"],
                )
                if self.unclean:
                    host["health"]["unclean"] = True
                damaged = sorted(
                    day
                    for day in book.get("_damaged", ())
                    if "_damaged" in book["days"].get(day, {})
                )
                if damaged:
                    host["health"]["damaged"] = damaged
                if compact is not None:
                    host["activity"] = True
                elif skip_report:
                    host["host"] = dict(rows = [], incomplete = True)
                else:
                    usage = self._usage_input(meter, today)
            elif self._owner_only(scope):
                host["ownerOnly"] = True
            sample = meter.point
            if sample and 0 <= now - sample["t"] <= 8000:
                current = dict(t = sample["t"], cpu = None, gpu = None)
                for sensor in ("cpu", "gpu"):
                    stamp = sample.get(sensor + "Stamp")
                    if stamp is None or (type(stamp) in (int, float) and 0 <= now - stamp <= 8000):
                        current[sensor] = sample.get(sensor)
                    if sensor == "cpu" and type(stamp) in (int, float) and math.isfinite(stamp):
                        current["cpuStamp"] = stamp
                sample = current
            else:
                sample = None
            # Older clients always receive a full snapshot. The opaque key is
            # scoped to this loaded ledger and changes on archive-only edits too.
            config = f"{meter.config}.{disk['revision']}"
            if compact is not None:
                host["config"] = config
            if compact != config:
                host.update(archives = meter.archives, plan = disk["plan"])
            if disk.get("damagedPlan"):
                host["damagedPlan"] = True
            view = deepcopy(
                dict(
                    initialized = disk["revision"] > 0,
                    revision = disk["revision"],
                    timezone = disk["timezone"],
                    today = today,
                    session = self.session,
                    history = history,
                    totals = totals,
                    **host,
                    sample = sample,
                    rate = _tariff(disk["plan"], now, tz),
                    error = meter.error,
                    busy = meter.busy or meter.waiting,
                    waiting = meter.waiting,
                )
            )
        if usage is not None:
            try:
                view["host"] = self._usage_result(scope, usage)
            except RuntimeError:
                view["host"] = dict(rows = [], incomplete = True)
        return view
