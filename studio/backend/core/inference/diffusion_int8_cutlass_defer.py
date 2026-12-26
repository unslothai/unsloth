# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CUTLASS int8 races for shapes with no stored verdict wait until after the first image; Triton int8 serves."""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import os
import threading
import time
from typing import Any, Callable, Optional

DEFER_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER"
IDLE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_IDLE_S"
MAX_RENDERS_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_MAX_RENDERS"
PER_RENDER_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_PER_RENDER"
HUGE_IDLE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_IDLE"
RACE_IDLE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_RACE_IDLE"
FIRST_WAIT_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_FIRST_WAIT_S"
HUGE_LATER_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_LATER"
HUGE_PACE_AFTER_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_HUGE_PACE_AFTER"
# RTX 30 (sm_86) whose Triton int8 GEMM lost to cuBLAS: race right after the load.
LOST_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_LOST"
WON_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_WON"
_HUGE_PACE_AFTER = 320
# back-to-back renders the staged winners wait for the 16384-row race
_HUGE_HOLD = 2
RENDER_CHECK_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_RENDER_CHECK"
# render check: renders timed per side, most renders the release may wait, margin to keep winners
_CHECK_RENDERS = 2
_CHECK_HOLD_MAX = 4
_CHECK_MARGIN = 0.005
_FIRST_WAIT_S = 4.0
# consecutive give-ways of an eager job's units before each render waits for one
_PACE_YIELDS = 2
PRICE_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_PRICE"
# Credit rate of a priced point with no short-timing win, so a back-to-back client finishes it.
_PRICE_FLOOR = 0.005
_FIRST_WAIT_MAX_S = 60.0
_IDLE_S = 2.0
_IDLE_MAX_S = 600.0
# 0 = never drain into a back-to-back render, which would stall that render.
_MAX_RENDERS = 0
_PER_RENDER = 1
# how long a render waits for a resumable quota unit before that unit stops
_QUOTA_SLICE_S = 0.1
_WAIT_MAX_S = 600.0
_WAIT_POLL_S = 0.1
_RETRY_S = 0.5
_CANCEL_WAIT_S = 60.0

# The arming owner, set by image load/render; None = not armed: video keeps racing at load.
_ALLOWED: contextvars.ContextVar[Optional[int]] = contextvars.ContextVar(
    "unsloth_int8_cutlass_defer_allowed", default = None
)
_OWNERS = itertools.count(1)


def enabled() -> bool:
    raw = (os.environ.get(DEFER_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def allowed() -> bool:
    return enabled() and _ALLOWED.get() is not None


def current_owner() -> Optional[int]:
    return _ALLOWED.get()


def arm() -> Any:
    return _ALLOWED.set(next(_OWNERS))


def disarm(token: Any) -> None:
    owner = _ALLOWED.get()
    _ALLOWED.reset(token)
    if owner is not None and _HELD:
        _release_held(owner)


@contextlib.contextmanager
def allow():
    token = arm()
    try:
        yield
    finally:
        disarm(token)


def lost_enabled() -> bool:
    raw = (os.environ.get(LOST_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def won_enabled() -> bool:
    raw = (os.environ.get(WON_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def max_renders() -> int:
    """Back-to-back renders before the pending race runs regardless of idle; 0 = no bound."""
    raw = (os.environ.get(MAX_RENDERS_ENV) or "").strip()
    try:
        value = int(raw) if raw else _MAX_RENDERS
    except ValueError:
        value = _MAX_RENDERS
    return max(0, value)


def per_render() -> int:
    raw = (os.environ.get(PER_RENDER_ENV) or "").strip()
    try:
        value = int(raw) if raw else _PER_RENDER
    except ValueError:
        value = _PER_RENDER
    return max(0, value)


def huge_idle() -> bool:
    raw = (os.environ.get(HUGE_IDLE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def huge_later() -> bool:
    raw = (os.environ.get(HUGE_LATER_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no") or not huge_idle():
        return False
    try:
        from . import diffusion_int8_cutlass as cut
        return bool(cut.quick_race_enabled() and race_idle() and per_render())
    except Exception:  # noqa: BLE001
        return False


def huge_pace_after() -> int:
    """Back-to-back renders before an idle-only 16384-row race runs one shape per render; 0 = idle only."""
    raw = (os.environ.get(HUGE_PACE_AFTER_ENV) or "").strip()
    try:
        value = int(raw) if raw else _HUGE_PACE_AFTER
    except ValueError:
        value = _HUGE_PACE_AFTER
    return max(0, value)


def first_wait_seconds() -> float:
    """How long the render after the first image may wait for an eager race, from that image's end; 0 = never."""
    raw = (os.environ.get(FIRST_WAIT_ENV) or "").strip()
    try:
        value = float(raw) if raw else _FIRST_WAIT_S
    except ValueError:
        value = _FIRST_WAIT_S
    if value != value:
        value = _FIRST_WAIT_S
    return max(0.0, min(_FIRST_WAIT_MAX_S, value))


def pricing_enabled() -> bool:
    raw = (os.environ.get(PRICE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def race_idle() -> bool:
    raw = (os.environ.get(RACE_IDLE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def idle_seconds() -> float:
    raw = (os.environ.get(IDLE_ENV) or "").strip()
    try:
        value = float(raw) if raw else _IDLE_S
    except ValueError:
        value = _IDLE_S
    if value != value:
        value = _IDLE_S
    return max(0.0, min(_IDLE_MAX_S, value))


class _Job:
    __slots__ = (
        "index",
        "owner",
        "units",
        "logger",
        "before",
        "after",
        "n_shapes",
        "won",
        "cancelled",
        "drain",
        "promote_after",
        "eager",
        "waited",
        "gave_way",
        "paced",
        "finished",
        "pace_after",
        "idle_renders",
        "priced",
        "credit",
        "rate",
        "price_noted",
        "charged",
        "resumable",
    )

    def __init__(
        self,
        index: Any,
        owner: Any,
        logger: Any,
        before: Callable,
        after: Callable,
        drain: bool = True,
        promote_after: int = 0,
    ) -> None:
        self.index = index
        # its units keep their finished steps when stopped (``schedule``)
        self.resumable = False
        # its units start right after a render ends and give way to the next one (``eager``)
        self.eager = False
        self.waited = False
        # units that gave way to a render in a row; past ``_PACE_YIELDS`` the job is ``paced``
        self.gave_way = 0
        self.paced = False
        self.finished = 0
        self.pace_after = 0
        self.idle_renders = 0
        # unit -> seconds of sustained timing it needs; render seconds x rate buy it
        self.priced: dict = {}
        self.credit = 0.0
        self.rate = 0.0
        self.price_noted = False
        self.charged = False  # the worker charged the credit for a unit a render waited for
        self.owner = owner
        self.drain = drain
        # back-to-back renders after which an idle-only job becomes a drain job (0 = never)
        self.promote_after = promote_after
        # one weight shape each: False = retried after _RETRY_S, an int = shapes whose winner it published
        self.units: list = []
        self.logger = logger
        self.before = before
        self.after = after
        self.n_shapes = 0
        self.won = 0
        # set under _COND by cancel: nothing of this job publishes or runs after that
        self.cancelled = False


_COND = threading.Condition(threading.Lock())
_JOBS: dict = {}
_STATE: dict = {
    "active": 0,
    "last_end": None,
    "rendered": False,  # a render ended since the jobs were scheduled
    "running": False,
    "job": None,
    "refresh": False,  # winners landed since the last render began: it re-records its graphs
    "thread": None,
    "busy": None,
    "ended": 0,  # back-to-back outermost renders with the race pending
    "drain": False,
    "retry_at": 0.0,
    "gave_up": False,  # hit _WAIT_MAX_S: no more waits for this load
    "quota": 0,  # shapes the last render's end owes: the next render waits for them
    "quota_wait": False,
    "held_from": None,
    "sliced": False,
    "trickle": False,  # the running unit is a quota unit, not an idle-spell one
    "staged": False,
    "released": False,  # the pending refresh starts the render check's CUTLASS side
    "again": False,  # one more re-record after the next
    "huge_won": False,
    "unit": None,
    "waiting": 0,
    "began": None,
    "priced_now": False,
    "lead": False,  # units may run before the first render (``hold(give_way = True)``)
    "lead_next": False,  # a held race released during a render drains once that render ends
}
_STATUS: dict = {
    "state": "none",
    "scheduled_at": None,
    "started_at": None,
    "done_at": None,
    "shapes": 0,
    "raced": 0,
    "won": 0,
    "waits": 0,
    "drains": 0,
    "trickled": 0,
    "gave_up": 0,
    "slices": 0,
    "yields": 0,
    "max_wait_ms": 0.0,
    "priced": 0,
    "error": None,
}


def status() -> dict:
    with _COND:
        out = dict(_STATUS)
        out["pending_units"] = sum(len(j.units) for j in _JOBS.values())
        out["running"] = bool(_STATE["running"])
    return out


def refresh_pending() -> bool:
    with _COND:
        return bool(_STATE["refresh"] or _STATE["staged"])


def refreshes() -> int:
    return _REFRESHES[0]


def pending(index: Any = None) -> bool:
    with _COND:
        if index is None:
            return bool(_JOBS)
        return any(key[0] == index for key in _JOBS)


def schedule(
    index: Any,
    units: list,
    logger: Any,
    before: Callable,
    after: Callable,
    owner: Any = None,
    drain: bool = True,
    promote_after: int = 0,
    pace_after: int = 0,
    resumable: bool = False,
) -> None:
    """resumable units keep finished steps; drain = False runs in idle spells until promote_after."""
    if owner is None:
        owner = current_owner() or 0
    # never share a job with other idle-only units: the step check's pairs would run on the render quota
    key = (
        (index, owner)
        if drain
        else (index, owner, "idle", "paced")
        if pace_after > 0
        else (index, owner, "idle")
    )
    with _COND:
        job = _JOBS.get(key)
        if job is None:
            job = _JOBS[key] = _Job(index, owner, logger, before, after, drain, promote_after)
            job.pace_after = max(0, int(pace_after))
            job.resumable = bool(resumable)
            job.units.append(before)
        elif after is not job.after:
            job.after = _chain(job.after, after)
            job.resumable = job.resumable and bool(resumable)
        job.units.extend(units)
        job.n_shapes += len(units)
        if _STATUS["state"] not in ("pending", "running"):
            _STATUS.update(scheduled_at = time.time(), started_at = None, shapes = 0, raced = 0, won = 0)
            _STATE["ended"] = 0
            _STATE["gave_up"] = False
        _STATUS.update(state = "pending", done_at = None, error = None)
        _STATUS["shapes"] += len(units)
        _COND.notify_all()


# owner -> [(index, units, logger, before, after, give_way)] held until that owner's load returns
_HELD: dict = {}


def hold(
    index: Any,
    units: list,
    logger: Any,
    before: Callable,
    after: Callable,
    owner: Any = None,
    give_way: bool = False,
) -> None:
    """give_way: the units yield to the first render."""
    if owner is None:
        owner = current_owner() or 0
    with _COND:
        _HELD.setdefault(owner, []).append((index, list(units), logger, before, after, give_way))


def held(owner: Any = None) -> bool:
    with _COND:
        return bool(_HELD) if owner is None else bool(_HELD.get(owner))


def _release_held(owner: Any) -> None:
    with _COND:
        jobs = _HELD.pop(owner, None)
    if not jobs:
        return
    for index, units, logger, before, after, _give_way in jobs:
        schedule(index, units, logger, before = before, after = after, owner = owner)
    with _COND:
        if not _drain_jobs():
            return
        lead = all(job[-1] for job in jobs)
        if _STATE["active"]:
            # a render began before the load returned: the race starts when it ends
            _STATE["lead_next"] = True
            _STATE["lead"] = lead
        elif lead and not _STATE["rendered"]:
            _STATE["lead"] = _STATE["lead_next"] = True
            _STATE["last_end"] = time.perf_counter() - idle_seconds()
            _ensure_worker()
        else:
            _STATE["drain"] = True
            _ensure_worker()
        _COND.notify_all()


def eager(index: Any, owner: Any = None) -> bool:
    try:
        from . import diffusion_int8_cutlass as cut
        if not (cut.quick_race_enabled() and race_idle() and per_render()):
            return False
    except Exception:  # noqa: BLE001
        return False
    if owner is None:
        owner = current_owner() or 0
    with _COND:
        job = _JOBS.get((index, owner))
        if job is None:
            return False
        job.eager, job.drain, job.promote_after = True, False, 0
        if not _drain_jobs():
            _STATE["quota"] = 0
        _COND.notify_all()
    return True


def _eager_left() -> bool:
    """Caller holds _COND: an eager job is queued, the render check's Triton side is pending, or a paced race is."""
    return any(job.eager for job in _JOBS.values()) or _check_holds() or _paced_left()


def _paced_left() -> bool:
    """Caller holds _COND: the paced 16384-row race's winners re-record with the eager race's."""
    return not _STATE["gave_up"] and any(
        job.pace_after and (job.drain or job.idle_renders < min(_HUGE_HOLD, job.pace_after))
        for job in _JOBS.values()
    )


def _release_staged() -> None:
    """Caller holds _COND."""
    _STATE["staged"], _STATE["refresh"], _STATE["released"] = False, True, True


def render_check_enabled() -> bool:
    raw = (os.environ.get(RENDER_CHECK_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


# render check: renders timed on the Triton kernel, then on the re-recorded winners
_CHECK: dict = {
    "on": False,
    "fn": None,
    "owner": None,
    "won": 0,
    "phase": "",
    "t": {},
    "c": {},
    "held": 0,
    "key": None,
    "t0": None,
    "skip": True,
    "c_seen": 0,
}


def _check_clear() -> None:
    _CHECK.update(
        on = False,
        fn = None,
        owner = None,
        won = 0,
        phase = "",
        t = {},
        c = {},
        held = 0,
        key = None,
        t0 = None,
        skip = True,
        c_seen = 0,
    )


def verify(fn: Callable[[bool, float, float], Any]) -> bool:
    """Arm the render check: per-shape timings can pick tiles that run slower inside a whole render."""
    if not render_check_enabled():
        return False
    owner = current_owner() or 0
    with _COND:
        # a layer-split load arms one check per card: one render times them all
        if (
            _CHECK["on"]
            and _CHECK["owner"] == owner
            and _CHECK["phase"] == "t"
            and not _CHECK["t"]
            and not _CHECK["c"]
        ):
            _CHECK["fn"].append(fn)
            return True
        _check_clear()
        _CHECK.update(on = True, fn = [fn], owner = owner, phase = "t")
    return True


def _check_timing() -> bool:
    return bool(
        _CHECK["on"]
        and _CHECK["phase"] == "c"
        and _CHECK["c_seen"] < _CHECK_HOLD_MAX + _CHECK_RENDERS
    )


def _check_holds() -> bool:
    """Caller holds _COND: staged winners wait for the Triton side of the render check."""
    if (
        not _CHECK["on"]
        or _CHECK["phase"] != "t"
        or not _STATE["staged"]
        or _CHECK["held"] >= _CHECK_HOLD_MAX
    ):
        return False
    return not any(len(v) >= _CHECK_RENDERS for v in _CHECK["t"].values())


def _check_end(
    busy: Optional[Callable[[], bool]],
    timed: bool = True,
    variant: Any = None,
) -> Optional[tuple]:
    """Caller holds _COND at the outermost render end; returns (fns, keep, triton_s, cutlass_s) once decided."""
    if not _CHECK["on"]:
        return None
    if _CHECK["phase"] == "c":
        _CHECK["c_seen"] += 1
    key, t0, skip = _CHECK["key"], _CHECK["t0"], _CHECK["skip"]
    _CHECK.update(key = None, t0 = None, skip = True)
    if (
        _CHECK["phase"] == "t"
        and _STATE["staged"]
        and not any(job.eager and job.units for job in _JOBS.values())
    ):
        _CHECK["held"] += 1
    try:
        busy_now = bool(busy is not None and busy())
    except Exception:  # noqa: BLE001
        busy_now = True
    if busy_now and _CHECK["phase"] == "t":
        # a background compile changes what a render runs: earlier Triton samples are stale
        _CHECK["t"].clear()
    if key is None or t0 is None or skip or busy_now or not timed:
        return None
    if variant is not None:
        key = (key, variant)
    side = _CHECK[_CHECK["phase"]]
    side.setdefault(key, []).append(time.perf_counter() - t0)
    if _CHECK["phase"] == "t":
        return None
    tri, cut_ = _CHECK["t"].get(key) or [], _CHECK["c"][key]
    if len(tri) < _CHECK_RENDERS or len(cut_) < _CHECK_RENDERS:
        return None
    # the faster render of each side: what slows one render (a compile, a stalled host) is not the kernel
    t_s, c_s = min(tri), min(cut_)
    fns = _CHECK["fn"]
    _check_clear()
    return fns, c_s <= t_s * (1.0 + _CHECK_MARGIN), t_s, c_s


def _first_wait_job() -> Optional[_Job]:
    """Caller holds _COND."""
    if not _STATE["rendered"] or not first_wait_seconds():
        return None
    for j in _JOBS.values():
        if j.eager and not j.waited:
            if _has_work(j):
                return j
            if j.priced:
                j.waited = True
    return None


def _has_work(job: _Job) -> bool:
    """Caller holds _COND."""
    if _STATE["job"] is job and _STATE["running"]:
        unit = _STATE["unit"]
        if unit is None or not _priced_out(job, unit):
            return True
    return any(not _priced_out(job, u) for u in job.units)


def _priced_out(job: _Job, unit: Any) -> bool:
    """Caller holds _COND."""
    cost = job.priced.get(unit) if job.priced else None
    return cost is not None and job.credit < cost


def _paid(job: _Job) -> bool:
    """Caller holds _COND."""
    if not job.priced:
        return False
    units = list(job.units)
    if _STATE["job"] is job and _STATE["running"] and _STATE["unit"] is not None:
        units.append(_STATE["unit"])
    return any(u in job.priced and job.credit >= job.priced[u] for u in units)


def _live_eager(job: _Job) -> bool:
    """Caller holds _COND."""
    return job.eager and (not job.units or any(not _priced_out(job, u) for u in job.units))


def _idle_spell() -> bool:
    """Caller holds _COND."""
    return (
        not _STATE["active"]
        and not _STATE["waiting"]
        and _STATE["last_end"] is not None
        and time.perf_counter() - _STATE["last_end"] >= idle_seconds()
    )


def _paced_job() -> Optional[_Job]:
    """Caller holds _COND."""
    if not first_wait_seconds():
        return None
    return next(
        (j for j in _JOBS.values() if j.eager and (j.paced or _paid(j)) and _has_work(j)), None
    )


def _held_off(job: _Job) -> bool:
    """Caller holds _COND."""
    return not (_STATE["running"] and _STATE["job"] is job) and _busy()


def _job_left(job: _Job) -> bool:
    """Caller holds _COND."""
    return any(j is job for j in _JOBS.values()) or _STATE["job"] is job


def _eager_jobs() -> bool:
    """Caller holds _COND."""
    return any(job.eager for job in _JOBS.values())


def _chain(first: Callable, then: Callable) -> Callable:
    def after() -> Any:
        try:
            first()
        finally:
            then()

    return after


def _drain_jobs() -> bool:
    """Caller holds _COND."""
    return any(job.drain for job in _JOBS.values())


def _quota_units() -> bool:
    """Caller holds _COND."""
    return any(job.drain for job in _JOBS.values())


def _starved() -> bool:
    bound = max_renders()
    return bool(
        bound
        and not _STATE["gave_up"]
        and _drain_jobs()
        and _STATE["rendered"]
        and _STATE["ended"] >= bound
        and not _busy()
    )


def _arm_drain() -> Optional[tuple]:
    """Caller holds _COND."""
    if _STATE["drain"]:
        return None
    _STATE["drain"] = True
    _STATUS["drains"] += 1
    _ensure_worker()
    _COND.notify_all()
    return ([job.logger for job in _JOBS.values() if job.logger is not None], _STATE["ended"])


def _log_drain(drained: Optional[tuple]) -> None:
    if drained and drained[0]:
        drained[0][0].info(
            "diffusion.int8_gemm: %d render(s) ran back to back on the Triton int8 GEMM with the CUTLASS race "
            "pending; the race runs now and the next render waits for what is left (%s=0 waits for an idle "
            "spell instead)",
            drained[1],
            MAX_RENDERS_ENV,
        )


def render_begin(cancel: Any = None, key: Any = None) -> bool:
    """True once if winners landed: re-record CUDA graphs. key None = not timed by the render check."""
    drained = None
    gave_up = False
    entered = time.perf_counter()
    first_waited = False
    paced_waited = False
    priced_wait = False
    with _COND:
        job = _first_wait_job() if not _STATE["active"] else None
        paced = _paced_job() if job is None and not _STATE["active"] else None
        _STATE["waiting"] += 1
        if paced is not None:
            # Wait for one whole unit: a unit cut at a budget starts over and may never end.
            target = paced.finished + 1
            budget = entered + _FIRST_WAIT_MAX_S
            priced_wait = _paid(paced)
            while (
                _job_left(paced)
                and _has_work(paced)
                and not _held_off(paced)
                and paced.finished < target
                and time.perf_counter() < budget
                and not (cancel is not None and cancel.is_set())
            ):
                paced_waited = True
                _COND.wait(min(_WAIT_POLL_S, max(0.0, budget - time.perf_counter())))
            if paced.rate > 0 and paced_waited and not paced.charged:
                paced.credit -= time.perf_counter() - entered
            paced.charged = False
        if job is not None:
            job.waited = True
            budget = (_STATE["last_end"] or entered) + first_wait_seconds()
            while (
                _job_left(job)
                and _has_work(job)
                and not _held_off(job)
                and time.perf_counter() < budget
                and not (cancel is not None and cancel.is_set())
            ):
                first_waited = True
                _COND.wait(min(_WAIT_POLL_S, max(0.0, budget - time.perf_counter())))
            job.charged = False
        _STATE["waiting"] -= 1
        _STATE["active"] += 1
        flying = ("quota" if _STATE["trickle"] else "idle") if _STATE["running"] else None
        flying_job = _STATE["job"] if _STATE["running"] else None
        huge_paced = bool(flying_job is not None and flying_job.pace_after and flying_job.drain)
        waited = False
        deadline = time.perf_counter() + _WAIT_MAX_S

        def stop() -> bool:
            if cancel is not None and cancel.is_set():
                return True
            return time.perf_counter() >= deadline

        draining = False
        quota_timed_out = False
        if _STATE["active"] == 1:
            _STATE["held_from"] = time.perf_counter()
        if _STATE["active"] == 1 and (_STATE["drain"] or _starved()):
            drained = _arm_drain()
            draining = True
            while (_drain_jobs() or _STATE["running"]) and not stop():
                waited = True
                _COND.wait(_WAIT_POLL_S)
        elif _STATE["active"] == 1 and _STATE["quota"] > 0:
            _STATE["quota_wait"] = True
            _COND.notify_all()
            while (
                _STATE["quota"] > 0
                and _quota_units()
                and not _STATE["gave_up"]
                and not stop()
                and not _busy()
            ):
                waited = True
                _COND.wait(_WAIT_POLL_S)
            quota_timed_out = (
                _STATE["quota"] > 0
                and _quota_units()
                and not _STATE["gave_up"]
                and not _busy()
                and not (cancel is not None and cancel.is_set())
                and stop()
            )
            _STATE["quota_wait"] = False
        if _STATE["active"] == 1:
            _STATE["quota"] = 0
        while _STATE["running"] and not _STATE["gave_up"] and not stop():
            waited = True
            _COND.wait(_WAIT_POLL_S)
        _STATE["held_from"] = None
        if draining:
            _STATE["drain"] = False
        if (
            not _STATE["gave_up"]
            and (_STATE["running"] or (draining and _drain_jobs()) or quota_timed_out)
            and not (cancel is not None and cancel.is_set())
        ):
            _STATE["gave_up"] = True
            _STATUS["gave_up"] += 1
            gave_up = True
        waited = waited or first_waited or paced_waited
        waited_ms = (time.perf_counter() - entered) * 1000.0
        if waited:
            _STATUS["waits"] += 1
            _STATUS["max_wait_ms"] = max(_STATUS["max_wait_ms"], round(waited_ms, 1))
        refresh = False
        if _STATE["active"] == 1:  # a nested pass never drops the outer render's graphs
            _STATE["began"] = time.perf_counter()
            refresh, _STATE["refresh"] = _STATE["refresh"], False
            released, _STATE["released"] = _STATE["released"], False
            _REFRESHES[0] += bool(refresh)
            if refresh and _STATE.get("again"):
                _STATE["again"] = False
                _AFTER_RENDER.append((None, request_refresh))
            if _CHECK["on"]:
                if refresh and _CHECK["phase"] == "t" and (released or not _eager_left()):
                    _CHECK["phase"] = "c"
                compiling = _busy()
                if compiling and _CHECK["phase"] == "t":
                    _CHECK["t"].clear()
                _CHECK.update(
                    key = key,
                    t0 = time.perf_counter(),
                    skip = refresh or not _STATE["rendered"] or _STATE["running"] or compiling,
                )
        loggers = [job.logger for job in _JOBS.values() if job.logger is not None]
        if not loggers and _STATE["job"] is not None and _STATE["job"].logger is not None:
            loggers = [_STATE["job"].logger]
    _log_drain(drained)
    if waited and loggers:
        loggers[0].info(
            "diffusion.int8_gemm: render waited %.0f ms on the deferred CUTLASS race (%s)",
            waited_ms,
            "the whole race"
            if draining
            else "the race's one wait after the first image"
            if first_waited
            else "one sustained-timed race point the renders since paid for (priced)"
            if paced_waited and priced_wait
            else "one unit of a race that kept giving way (paced)"
            if paced_waited
            else "one 16384-row shape: no idle spell came for that race (paced)"
            if huge_paced
            else ("an idle-spell unit in flight" if flying == "idle" else "its quota unit"),
        )
    if gave_up and loggers:
        loggers[0].warning(
            "diffusion.int8_gemm: the deferred CUTLASS race did not finish within %.0f s; this render runs on the "
            "Triton int8 GEMM and no render waits on the race again for this load",
            _WAIT_MAX_S,
        )
    return refresh


_AFTER_RENDER: list = []
_REFRESHES = [0]


def after_render(fn: Callable[[], Any], owner: Any = None) -> None:
    """Runs fn at the next outermost render end, still counted as active."""
    with _COND:
        _AFTER_RENDER.append((owner if owner is not None else (current_owner() or 0), fn))


def request_refresh() -> None:
    with _COND:
        if _STATE["trickle"] and _STATE["job"] is not None:
            _STATE["staged"] = True
        else:
            _STATE["refresh"] = True


def render_end(
    busy: Optional[Callable[[], bool]] = None,
    timed: bool = True,
    variant: Any = None,
) -> None:
    """timed=False: cancelled or failed, no sample for the render check."""
    drained = None
    hooks: list = []
    checked = None
    paced_now: list = []
    released = False
    with _COND:
        if _STATE["active"] <= 1:
            checked = _check_end(busy, timed, variant)
            if (
                _CHECK["on"]
                and _STATE["staged"]
                and not _STATE["running"]
                and not _quota_units()
                and not _eager_left()
            ):
                _release_staged()  # the render check's Triton side is done
        if _STATE["active"] <= 1 and _AFTER_RENDER:
            hooks, _AFTER_RENDER[:] = [fn for _o, fn in _AFTER_RENDER], []
    for fn in hooks:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a hook never fails the render
            _STATUS["error"] = f"{type(exc).__name__}: {exc}"
    with _COND:
        _STATE["active"] = max(0, _STATE["active"] - 1)
        now = time.perf_counter()
        if not _STATE["active"] and _STATE["began"] is not None:
            ran = max(0.0, now - _STATE["began"])
            _STATE["began"] = None
            for job in _JOBS.values():
                if job.eager and job.priced and not job.cancelled:
                    job.credit += job.rate * ran
        _STATE["last_end"] = now
        _STATE["rendered"] = True
        if busy is not None:
            _STATE["busy"] = busy
        if _JOBS and not _STATE["active"]:
            _STATE["ended"] += 1
            # Never pace while the check times its CUTLASS side: pacing skews it.
            check_on = _check_timing()
            eager_left, busy_now, gave_up = _eager_jobs(), _busy(), _STATE["gave_up"]
            for job in _JOBS.values():
                if not job.drain and 0 < job.promote_after <= _STATE["ended"]:
                    job.drain = True
                if (
                    not job.drain
                    and job.pace_after > 0
                    and not eager_left
                    and not check_on
                    and not busy_now
                    and not gave_up
                ):
                    job.idle_renders += 1
                    if job.idle_renders >= job.pace_after:
                        job.drain = True
                        paced_now.append(job)
                    elif job.idle_renders == _HUGE_HOLD:
                        released = True
            if (
                released
                and _STATE["staged"]
                and not _STATE["running"]
                and not _quota_units()
                and not _eager_left()
            ):
                # the winners stop waiting for a 16384-row race no idle spell came for
                _release_staged()
            if _STATE["lead_next"] and _drain_jobs() and not (_STATE["lead"] and _busy()):
                _STATE["lead_next"] = False
                _STATE["drain"] = True
                _ensure_worker()
            elif _starved():
                drained = _arm_drain()
            elif _drain_jobs() and not _STATE["gave_up"] and not _busy():
                _STATE["quota"] = per_render()
        if _JOBS:
            _ensure_worker()
        _COND.notify_all()
    _log_drain(drained)
    for job in paced_now:
        if job.logger is not None:
            job.logger.info(
                "diffusion.int8_gemm: %d back-to-back render(s) and no idle spell for the 16384-row CUTLASS race on "
                "cuda:%s; it now runs %d weight shape(s) per render, each to the end, and the next render waits for "
                "them (%s=0 keeps it on idle spells)",
                job.pace_after,
                job.index,
                max(1, per_render()),
                HUGE_PACE_AFTER_ENV,
            )
    if checked is not None:
        fns, keep, t_s, c_s = checked
        for fn in fns:
            try:
                fn(keep, t_s, c_s)
            except Exception as exc:  # noqa: BLE001 - a hook never fails the render
                _STATUS["error"] = f"{type(exc).__name__}: {exc}"


class _UnitStop:
    __slots__ = ("fired", "idle_only")

    def __init__(self) -> None:
        self.fired = False
        # Timings started only because nothing waited stop once a render waits.
        self.idle_only = False

    def price(self, seconds: float, win: float) -> bool:
        if not pricing_enabled():
            return True
        try:
            from . import diffusion_int8_cutlass as cut
            cap = float(cut._QUICK_WIN)
        except Exception:  # noqa: BLE001
            cap = 0.08
        with _COND:
            job, unit = _STATE["job"], _STATE["unit"]
            if job is None or unit is None or not job.eager or job.cancelled:
                return True
            job.rate = max(job.rate, min(cap, max(_PRICE_FLOOR, float(win))))
            cost = max(job.priced.get(unit, 0.0), float(seconds))
            job.priced[unit] = cost
            if job.credit >= cost:
                return True
            if _idle_spell():
                self.idle_only = True
                return True
            _STATE["priced_now"] = True
            _STATUS["priced"] += 1
            note = not job.price_noted
            job.price_noted = True
            logger, index, rate = job.logger, job.index, job.rate
        if note and logger is not None:
            logger.info(
                "diffusion.int8_gemm: a deferred CUTLASS race point on cuda:%s needs %.1f s of sustained timing (its "
                "short timings: %.1f%% ahead of the Triton kernel); no render waits for such points until the renders "
                "since would have saved that much at %.1f%% of their time; idle spells run them meanwhile (%s=0 waits "
                "as before)",
                index,
                cost,
                100.0 * float(win),
                100.0 * rate,
                PRICE_ENV,
            )
        self.fired = True
        return False

    def __call__(self) -> bool:
        if self.idle_only and _STATE["waiting"] and not _STATE["drain"]:
            job = _STATE["job"]
            if job is not None and _priced_out(job, _STATE["unit"]):
                if not self.fired:
                    self.fired = True
                    with _COND:
                        _STATUS["yields"] += 1
                return True
        if _STATE["drain"] or not idle_unit_should_yield():
            return False
        if not self.fired:
            self.fired = True
            job = _STATE["job"]
            if job is None or not job.cancelled:
                with _COND:
                    _STATUS["yields"] += 1
        return True


class _SliceStop:
    __slots__ = ("fired", "steps")

    def __init__(self) -> None:
        self.fired = False
        self.steps = 0

    def __call__(self) -> bool:
        self.steps += 1
        job, held = _STATE["job"], _STATE["held_from"]
        if job is not None and job.cancelled:
            return True
        if (
            self.steps > 1
            and held is not None
            and not _STATE["drain"]
            and time.perf_counter() - held >= _QUOTA_SLICE_S
        ):
            if not self.fired:
                self.fired = True
                with _COND:
                    _STATE["sliced"] = True
                    _STATUS["slices"] += 1
            return True
        return False


def unit_stop() -> Any:
    """None for units a render waits for: a stop adds syncs to the timings."""
    job = _STATE["job"]
    if race_idle() and _STATE["trickle"] and not _STATE["drain"]:
        return _SliceStop() if job is not None and job.resumable else None
    if not race_idle() or _STATE["trickle"] or _STATE["drain"]:
        return None
    return _UnitStop()


def rendering() -> bool:
    with _COND:
        return _STATE["active"] > 0


def huge_unit_should_yield() -> bool:
    """Paced 16384-row units run to the end: cut, they start over and never finish."""
    job = _STATE["job"]
    if job is not None and job.pace_after and job.drain and not job.cancelled:
        return False
    return idle_unit_should_yield()


def idle_unit_should_yield() -> bool:
    job = _STATE["job"]
    if job is not None and job.cancelled:
        return True
    return bool(_STATE["active"]) and not _STATE["trickle"]


def should_yield(renders: bool = True) -> bool:
    job = _STATE["job"]
    return (renders and bool(_STATE["active"])) or (job is not None and job.cancelled)


def _ensure_worker() -> None:
    """Caller holds _COND."""
    if _STATE["thread"] is None:
        thread = threading.Thread(target = _worker, name = "unsloth-int8-cutlass-defer", daemon = True)
        thread.start()
        _STATE["thread"] = thread


def _busy() -> bool:
    fn = _STATE["busy"]
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001 - an unreadable check never blocks the race
        return False


def _idle_left() -> Optional[float]:
    """0 = now; None = wait for a notify."""
    if _STATE["drain"] and _drain_jobs():
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    if _STATE["quota_wait"] and _STATE["quota"] > 0 and _drain_jobs():
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    if _STATE["active"] or not (_STATE["rendered"] or _STATE["lead"]):
        return None
    if _busy():
        return 1.0
    if any(_live_eager(job) for job in _JOBS.values()):
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    if _STATE["waiting"]:
        return None
    since = time.perf_counter() - (_STATE["last_end"] or 0.0)
    left = max(0.0, idle_seconds() - since)
    if left and _STATE["quota"] > 0 and _drain_jobs():
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    return left


def _eager_ready() -> bool:
    """Caller holds _COND."""
    return (
        any(_live_eager(job) for job in _JOBS.values())
        and time.perf_counter() >= _STATE["retry_at"]
    )


def _on_quota() -> bool:
    if _STATE["drain"] or _STATE["quota"] <= 0 or not _drain_jobs():
        return False
    if _STATE["quota_wait"]:
        return True
    return time.perf_counter() - (_STATE["last_end"] or 0.0) < idle_seconds()


def _worker() -> None:
    try:
        while True:
            with _COND:
                while True:
                    if not _JOBS:
                        return
                    left = _idle_left()
                    if left == 0.0:
                        break
                    _COND.wait(left)
                trickle = _on_quota()
                key = next(
                    (k for k, j in _JOBS.items() if j.drain or not (_STATE["drain"] or trickle)),
                    next(iter(_JOBS)),
                )
                if not (_STATE["drain"] or trickle) and not _JOBS[key].eager:
                    key = next((k for k, j in _JOBS.items() if j.pace_after and not j.eager), key)
                if (
                    not (_STATE["drain"] or trickle)
                    and not _JOBS[key].eager
                    and _eager_ready()
                    and (
                        _STATE["waiting"]
                        or time.perf_counter() - (_STATE["last_end"] or 0.0) < idle_seconds()
                    )
                ):
                    key = next(k for k, j in _JOBS.items() if _live_eager(j))
                if (
                    not (_STATE["drain"] or trickle)
                    and _JOBS[key].eager
                    and not _live_eager(_JOBS[key])
                    and not _idle_spell()
                ):
                    key = next((k for k, j in _JOBS.items() if _live_eager(j)), key)
                job = _JOBS[key]
                if not job.units:
                    _JOBS.pop(key)
                    unit = None
                    if trickle and job.drain and _STATE["quota"] > 0:
                        _STATE["quota"] -= 1
                else:
                    at = 0
                    if job.priced and not _idle_spell():
                        at = next(
                            (i for i, u in enumerate(job.units) if not _priced_out(job, u)), 0
                        )
                    unit = job.units.pop(at)
                    # the last unit's quota passes to the finalizer
                    owed = (
                        job.drain
                        and unit is not job.before
                        and _STATE["quota"] > 0
                        and bool(job.units)
                    )
                    if owed:
                        _STATE["quota"] -= 1
                    if trickle and unit is not job.before:
                        _STATUS["trickled"] += 1
                    if not (_STATE["drain"] or trickle):
                        _STATE["ended"] = 0
                    if _STATUS["started_at"] is None:
                        _STATUS["started_at"] = time.time()
                    _STATUS["state"] = "running"
                # the finalizer counts as running: cancel() waits for it
                _STATE["running"] = True
                _STATE["job"] = job
                _STATE["unit"] = unit
                _STATE["priced_now"] = False
                _STATE["trickle"] = trickle
                _STATE["sliced"] = False
                if not trickle and _STATE["staged"] and not job.eager and not _eager_left():
                    _release_staged()
            if unit is None:
                _finish(job)
                continue
            result: Any = True
            yields = _STATUS["yields"]
            t0 = time.perf_counter()
            try:
                result = unit()
            except Exception as exc:  # noqa: BLE001 - a failed shape keeps the Triton path
                _STATUS["error"] = f"{type(exc).__name__}: {exc}"
            took = time.perf_counter() - t0
            if result is False and _STATUS["yields"] != yields and job.logger is not None:
                job.logger.info(
                    "diffusion.int8_gemm: a deferred CUTLASS race unit on cuda:%s gave way to a render after %.2f s; "
                    "nothing of it was stored, it runs again in a later idle spell (%s=0 runs it to the end)",
                    job.index,
                    took,
                    RACE_IDLE_ENV,
                )
            with _COND:
                _STATE["running"] = False
                _STATE["job"] = None
                _STATE["unit"] = None
                _STATE["trickle"] = False
                sliced, _STATE["sliced"] = _STATE["sliced"] and result is False, False
                priced_now, _STATE["priced_now"] = _STATE["priced_now"], False
                if job.pace_after and unit is not job.before and result is not False:
                    job.idle_renders = 0
                if job.eager and unit is not job.before:
                    if result is False and _STATUS["yields"] != yields:
                        job.gave_way += 1
                        job.paced = job.paced or job.gave_way >= _PACE_YIELDS
                    elif result is not False:
                        job.gave_way = 0
                        job.finished += 1
                        if job.priced.pop(unit, None) and _STATE["waiting"]:
                            # Charged before the next unit is picked on the same credit.
                            job.credit -= took
                            job.charged = True
                if not job.cancelled:
                    if result is False and priced_now:
                        job.units.append(unit)
                        _STATE["retry_at"] = time.perf_counter()
                    elif result is False and sliced:
                        job.units.insert(0, unit)
                        _STATE["quota"] = 0
                        _STATUS["trickled"] -= 1
                        _STATE["retry_at"] = time.perf_counter()
                    elif result is False:
                        job.units.insert(0, unit)
                        if owed:
                            _STATE["quota"] += 1
                        if trickle and unit is not job.before:
                            _STATUS["trickled"] -= 1
                        if not trickle:
                            _STATE["last_end"] = time.perf_counter() - idle_seconds() + _RETRY_S
                        yielded = job.eager and _STATUS["yields"] != yields
                        _STATE["retry_at"] = time.perf_counter() + (0.0 if yielded else _RETRY_S)
                    else:
                        if unit is not job.before:
                            _STATUS["raced"] += 1
                        won = result if type(result) is int and result > 0 else 0
                        if won:
                            job.won += won
                            _STATUS["won"] += won
                            if job.eager and _CHECK["on"]:
                                _CHECK["won"] += won
                            if trickle or job.eager or _STATE["staged"]:
                                _STATE["staged"] = True
                            elif job.pace_after and job.units:
                                _STATE["huge_won"] = True
                            else:
                                _STATE["refresh"] = True
                    if _STATE["staged"] and not _quota_units() and not _eager_left():
                        _release_staged()
                _COND.notify_all()
    finally:
        with _COND:
            _STATE["thread"] = None
            _STATE["running"] = False
            _STATE["job"] = None
            _STATE["unit"] = None
            _STATE["priced_now"] = False
            _STATE["trickle"] = False
            if _JOBS and (_STATE["rendered"] or _STATE["lead"]):
                thread = threading.Thread(
                    target = _worker, name = "unsloth-int8-cutlass-defer", daemon = True
                )
                thread.start()
                _STATE["thread"] = thread
            _COND.notify_all()


def _finish(job: _Job) -> None:
    try:
        if not job.cancelled:
            job.after()
    except Exception as exc:  # noqa: BLE001
        _STATUS["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _COND:
            _STATE["running"] = False
            _STATE["job"] = None
            _STATE["trickle"] = False
            cancelled = job.cancelled
            if (
                not cancelled
                and job.eager
                and _CHECK["on"]
                and not _CHECK["won"]
                and not any(j.eager for j in _JOBS.values())
            ):
                # Clear the check, or a later refresh times renders against these stale Triton samples and judges the plan.
                _check_clear()
            if _STATE["staged"] and not _quota_units() and not _eager_left():
                _release_staged()
            if job.pace_after and _STATE["huge_won"]:
                _STATE["huge_won"] = False
                if not cancelled:
                    if _STATE["staged"]:
                        pass
                    else:
                        _STATE["refresh"] = True
            if job.pace_after and job.won and not cancelled and not _CHECK["on"]:
                # Graphs recorded at the switching render run slower: record again.
                _STATE["again"] = True
            if not cancelled and not _drain_jobs():
                _STATE["lead"] = _STATE["lead_next"] = False
            if not cancelled and not _JOBS:
                _STATE["drain"] = False
                _STATUS["state"] = "done"
                _STATUS["done_at"] = time.time()
            _COND.notify_all()
    if job.logger is not None and not cancelled:
        took = (
            (_STATUS["done_at"] or time.time()) - _STATUS["started_at"]
            if _STATUS["started_at"]
            else 0.0
        )
        job.logger.info(
            "diffusion.int8_gemm: deferred CUTLASS race done on cuda:%s in %.1f s: %d of %d weight shape(s) won%s",
            job.index,
            took,
            job.won,
            job.n_shapes,
            "; renders after each win re-record their CUDA graphs on it" if job.won else "",
        )


def cancel(timeout: float = _CANCEL_WAIT_S, owner: Any = None) -> None:
    """Waits for a unit in flight so no race outlives the weights."""
    with _COND:
        mine = lambda job: owner is None or job.owner == owner  # noqa: E731
        for held_owner in [o for o in _HELD if owner is None or o == owner]:
            _HELD.pop(held_owner, None)
        _AFTER_RENDER[:] = [h for h in _AFTER_RENDER if not (owner is None or h[0] == owner)]
        had = False
        for key in [key for key, job in _JOBS.items() if mine(job)]:
            _JOBS.pop(key).cancelled = True
            had = True
        flying = _STATE["job"]
        if flying is not None and mine(flying):
            flying.cancelled = True
            had = True
            deadline = time.perf_counter() + timeout
            while _STATE["job"] is flying and time.perf_counter() < deadline:
                _COND.wait(0.5)
        if owner is None or (_CHECK["on"] and _CHECK["owner"] == owner):
            _check_clear()
        if owner is None:
            _STATE["refresh"] = False
            _STATE["staged"] = False
            _STATE["released"] = False
            _STATE["quota"] = 0
            _STATE["quota_wait"] = False
            _STATE["rendered"] = False
            _STATE["busy"] = None
            _STATE["ended"] = 0
            _STATE["drain"] = False
            _STATE["lead"] = False
            _STATE["lead_next"] = False
            _STATE["gave_up"] = False
            _STATE["again"] = False
            _STATE["huge_won"] = False
        elif _STATE["staged"] and not _quota_units() and not _eager_left():
            _release_staged()
        if had and not _JOBS and _STATUS["state"] in ("pending", "running"):
            _STATUS["state"] = "cancelled"
        _COND.notify_all()


def _reset_for_tests() -> None:
    cancel(timeout = 5.0)
    with _COND:
        _STATE.update(
            active = 0,
            last_end = None,
            rendered = False,
            running = False,
            job = None,
            refresh = False,
            ended = 0,
            drain = False,
            retry_at = 0.0,
            gave_up = False,
            quota = 0,
            quota_wait = False,
            held_from = None,
            sliced = False,
            trickle = False,
            staged = False,
            released = False,
            again = False,
            huge_won = False,
            unit = None,
            waiting = 0,
            began = None,
            priced_now = False,
            lead = False,
            lead_next = False,
        )
        _HELD.clear()
        _STATUS.update(
            state = "none",
            scheduled_at = None,
            started_at = None,
            done_at = None,
            shapes = 0,
            raced = 0,
            won = 0,
            waits = 0,
            drains = 0,
            trickled = 0,
            gave_up = 0,
            yields = 0,
            slices = 0,
            max_wait_ms = 0.0,
            priced = 0,
            error = None,
        )
