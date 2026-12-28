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
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import date

from storage.sqlite_gate import is_busy_error
from utils.account_context import AccountContext, run_as
from utils.energy_math import _day, _tariff, empty_sum, erase, new_book, record
from utils.energy_store import (
    Conflict,
    get_timezone,
    validate_import,
    validate_plan,
    validate_timezone,
)

_log = logging.getLogger(__name__)
_DEFAULT = dict(
    currency = "RUB",
    mode = "gpu",
    enabled = False,
    extra = 0,
    efficiency = 100,
    rates = [""],
    slots = [dict(start = "00:00", zone = 0)],
)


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
    try:
        main, fallback = read_gpus()
        gpu = main if main.get("available") else fallback or {}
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
    keys = sorted(
        json.dumps(
            [
                dev.get(k)
                for k in ("index_kind", "index", "visible_ordinal", "name", "memory_total_gb")
            ]
        )
        for dev in devices
    )
    stamp = cpu.get("sampled_at_ms")
    point = dict(
        t = _now(),
        mono = time.monotonic_ns() // 1_000_000,
        cpu = _watts(cpu.get("power_draw_w")),
        cpuStamp = stamp,
        cpuTrace = cpu.get("power_history", []),
        gpu = sum(draws) if draws and None not in draws else None,
        gpuTrace = trace,
        gpuSet = json.dumps([gpu.get("backend"), gpu.get("backend_cuda_visible_devices"), keys]),
    )

    if settle:
        _finish_sample(point, read_cpu, lambda: read_trace(gpu))
    return point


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
    finishes = {row["id"]: row["finished_at"] * 1000 for row in future}
    windows.extend((row["started_at"] * 1000, finishes[row["id"]]) for row in future)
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
    busy: bool = False
    waiting: bool = False
    cache: dict = field(default_factory = dict)

    def totals(self, today, session):
        # Exclude today from the cache. Most ticks only touch this one day.
        book = self.disk["history"]
        if self.cache.get("day") != today:
            totals = {k: empty_sum() for k in ("Session", "Month", "All time")}
            for key, row in book["days"].items():
                if key == today:
                    continue
                _add(totals["All time"], row["sum"])
                if key[:7] == today[:7]:
                    _add(totals["Month"], row["sum"])
                if row["session"] == session:
                    _add(totals["Session"], row["run"])
            self.cache = dict(day = today, totals = totals)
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
    ):
        self.store, self.monitor, self.sampler = store, monitor, sampler
        self.now, self.interval = now, interval
        self.final_sampler = final_sampler or sampler
        self.session = uuid.uuid4().hex
        self.lock = threading.RLock()
        self.meters = {}
        self.closed = threading.Event()
        self.thread = threading.Thread(target = self._run, name = "studio-energy", daemon = True)
        self.lease = None
        self.loop = loop
        self.active = set(store.active())
        self.settling = set()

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
                self.active = set(self.store.active())
                self.meters.clear()
                self.lease = handle
                self.thread.start()
        except BaseException:
            handle.close()
            raise

    def stop(self):
        self.closed.set()
        if self.thread.is_alive():
            self.thread.join(timeout = 5)
        if self.thread.is_alive():
            _log.warning("Final electricity checkpoint is still pending")

    def _run(self):
        try:
            while not self.closed.is_set():
                start = time.monotonic()
                self.tick()
                self.closed.wait(
                    max(
                        0.25 if self.interval >= 1 else 0.005,
                        self.interval - (time.monotonic() - start),
                    )
                )
            self.tick(finalize = True)
        finally:
            self.closed.set()
            self.lease.close()

    def _get(self, scope):
        if scope not in self.meters:
            disk = self.store.load(scope, recover = True)
            if disk is None:
                disk = dict(
                    plan = deepcopy(_DEFAULT), timezone = "local", revision = 0, history = new_book()
                )
            # Recovery only mutates our snapshot. Commit the affected dates with
            # the next checkpoint, even if the new session has no settled sample.
            self.meters[scope] = _Meter(disk, dirty = disk["history"].pop("_dirty", set()))
        return self.meters[scope]

    def _advance(
        self,
        scope,
        meter,
        sample,
        finalize = False,
        edits = (),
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
        snapshot = run_as(
            AccountContext(*scope), self.monitor.energy_snapshot, scope[1], meter.cursor
        )
        if self.loop and not self.loop.is_closed() and snapshot["logging_enabled"]:
            self.loop.call_soon_threadsafe(self.monitor.schedule_energy_expiry, self.loop)
        uncertain = snapshot["partial"] or not snapshot["logging_enabled"] or meter.cursor is None
        events, future = [], []
        busy = False
        for row in [*meter.future, *snapshot["entries"]]:
            end = row["finished_at"]
            start = row["started_at"] * 1000
            done = end is not None
            if (
                done
                and end * 1000 > sample["t"]
                and end * 1000 <= max(sample["t"] + 1000, self.now())
            ):
                # The terminal callback arrived between reading the sensor and taking the cursor.
                future.append(row)
                done = False
            if start > sample["t"] and not done:
                continue
            busy |= not done
            events.append(
                dict(
                    id = row["id"],
                    start = start,
                    end = end * 1000 if done else sample["t"],
                    done = done,
                    tokens = (row["completion_tokens"] or 0) if done else 0,
                    partial = done
                    and (row["status"] != "completed" or row["completion_tokens"] is None),
                )
            )
        if previous:
            disk = meter.disk
            book = disk["history"]
            record(
                book,
                disk["plan"],
                previous,
                sample,
                self.session,
                events,
                uncertain = uncertain,
                tz = get_timezone(disk["timezone"]),
                finalize = finalize,
                edits = edits,
            )
            meter.dirty.update(book["_dirty"])
            if any(k != meter.cache.get("day") for k in book["_dirty"]):
                meter.cache.clear()
        meter.waiting = not finalize and _waiting_for_group(meter.disk["history"], events, future)
        meter.point, meter.cursor, meter.busy, meter.future = (
            sample,
            snapshot["cursor"],
            busy,
            [] if finalize else future,
        )

    def _save(
        self,
        scope,
        meter,
        expected,
        replace = False,
        dates = None,
    ):
        disk = meter.disk
        if not replace:
            book = disk["history"]
            days = {k: book["days"][k] for k in meter.dirty if k in book["days"]}
            disk = {**disk, "history": {**book, "days": days}}
        if meter.future:
            disk = {**disk, "history": {**disk["history"], "_future": meter.future}}
        self.store.save(scope, disk, expected, replace_days = replace, delete_range = dates)
        meter.dirty.clear()
        meter.error = False

    def _sample(self, finalize = False):
        try:
            return self.final_sampler() if finalize else self.sampler()
        except Exception:
            _log.warning("Electricity sensors unavailable")
            return dict(t = self.now(), mono = time.monotonic_ns() // 1000000, gpu = None, cpu = None)

    def tick(self, finalize = False):
        with self.lock:
            targets = list(self.active)
        if not targets:
            return
        point = self._sample(finalize)
        # All scopes share one SQLite writer. A busy database costs at most
        # one wait per poll (plus a final retry), independent of account count.
        blocked = False
        for scope in targets:
            with self.lock:
                if scope not in self.active or (not finalize and scope in self.settling):
                    continue
                try:
                    meter = self._get(scope)
                    self._advance(scope, meter, point, finalize)
                    book = meter.disk["history"]
                    unsettled = book.get("_tail", {}).get("at", 0) > book["last"]
                    if meter.dirty or meter.error or finalize or unsettled or meter.future:
                        if blocked:
                            # Continue sampling and advancing cursors. Keep each
                            # dirty set until this scope has committed successfully.
                            meter.error = True
                            continue
                        try:
                            self._save(scope, meter, meter.disk["revision"])
                        except (OSError, sqlite3.OperationalError):
                            if not finalize:
                                raise
                            # No next tick on shutdown. Retry the identical checkpoint,
                            # without polling sensors or charging the interval again.
                            self._save(scope, meter, meter.disk["revision"])
                except Exception as exc:
                    if isinstance(exc, sqlite3.OperationalError) and is_busy_error(exc):
                        blocked = True
                    meter = self.meters.get(scope)
                    if finalize:
                        _log.warning("Final electricity checkpoint failed (%s)", type(exc).__name__)
                    elif not meter or not meter.error:
                        _log.warning(
                            "Unable to checkpoint electricity (%s), will retry", type(exc).__name__
                        )
                    if meter:
                        meter.error = True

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
        if expected != prev.disk["revision"] or (scope in self.settling and not settling):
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
    ):
        with self.lock:
            prev = self._editable(scope, expected, settling = boundary is not None)
            disk = prev.disk
            old = disk["plan"]
            # Copy only for explicit edits, never on a three-second tick. Leave the live
            # checkpoint and cursor intact if committing the proposed change fails.
            meter = _Meter(imported) if imported else deepcopy(prev)
            disk = meter.disk
            if old["enabled"]:
                point = boundary if boundary is not None else self._sample()
                if plan is not None and boundary is None:
                    # Keep open request groups and delayed sensor curves intact through rate edits.
                    disk["plan"] = plan
                    self._advance(scope, meter, point, edits = [dict(at = point["t"], before = old)])
                else:
                    self._advance(scope, meter, point, finalize = boundary is not None)
            if dates:
                at = meter.point["t"] if meter.point else self.now()
                tz = get_timezone(disk["timezone"])
                erase(disk["history"], *dates, at = at, tz = tz)
                if dates[0] <= _day(at, tz) <= dates[1]:
                    meter.waiting = bool(meter.future)
                meter.dirty.update(disk["history"]["_dirty"])
                meter.cache.clear()
            if plan is not None:
                if old["currency"] != plan["currency"] and any(
                    row["sum"]["cost"] > 0 for row in disk["history"]["days"].values()
                ):
                    raise MeterCurrency()
                disk.update(plan = plan, timezone = timezone)
                meter.cache.clear()
            if disk["plan"]["enabled"]:
                if not old["enabled"]:
                    self._advance(scope, meter, self._sample())
            else:
                meter.point, meter.cursor, meter.future = None, None, []
                meter.busy = meter.waiting = False
            disk["revision"] = expected + 1
            self._save(scope, meter, expected, replace = imported is not None, dates = dates)
            self.meters[scope] = meter
            if disk["plan"]["enabled"]:
                self.active.add(scope)
            else:
                self.active.discard(scope)
            return self.view(scope)

    def configure(self, scope, plan, timezone, expected):
        plan = validate_plan(plan)
        timezone = validate_timezone(timezone)
        with self.lock:
            disk = self._editable(scope, expected).disk
            old = disk["plan"]
            if old["currency"] != plan["currency"] and any(
                row["sum"]["cost"] > 0 for row in disk["history"]["days"].values()
            ):
                raise MeterCurrency()
            if not old["enabled"] or (
                plan["enabled"]
                and disk["timezone"] == timezone
                and plan["currency"] == old["currency"]
            ):
                return self._edit(scope, expected, plan = plan, timezone = timezone)
            # Do not let a regular tick charge past the cutoff or block other
            # accounts while waiting for a delayed hardware publication.
            self.settling.add(scope)
        try:
            return self._edit(
                scope, expected, plan = plan, timezone = timezone, boundary = self._sample(finalize = True)
            )
        finally:
            with self.lock:
                self.settling.discard(scope)

    def migrate(self, scope, disk):
        return self._edit(scope, 0, imported = validate_import(disk))

    def delete(self, scope, first, last, expected):
        for key in (first, last):
            if (
                not isinstance(key, str)
                or len(key) != 10
                or (key != "0000-01-01" and date.fromisoformat(key).isoformat() != key)
            ):
                raise ValueError("Invalid date")
        return self._edit(scope, expected, dates = (first, last))

    def view(self, scope):
        with self.lock:
            meter = self._get(scope)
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
            history["days"] = {today: book["days"][today]} if today in book["days"] else {}
            sample = meter.point
            if sample and 0 <= now - sample["t"] <= 8000:
                sample = {
                    key: sample[key]
                    for key in ("t", "cpu", "gpu", "cpuStamp")
                    if key in sample and sample[key] is not None
                }
                sample.setdefault("cpu", None)
                sample.setdefault("gpu", None)
            else:
                sample = None
            return deepcopy(
                dict(
                    initialized = disk["revision"] > 0,
                    plan = disk["plan"],
                    revision = disk["revision"],
                    timezone = disk["timezone"],
                    today = today,
                    session = self.session,
                    history = history,
                    totals = meter.totals(today, self.session),
                    sample = sample,
                    rate = _tariff(disk["plan"], now, tz),
                    error = meter.error,
                    busy = meter.busy or meter.waiting,
                    waiting = meter.waiting,
                )
            )
