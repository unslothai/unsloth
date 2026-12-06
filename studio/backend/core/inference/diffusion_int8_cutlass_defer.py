# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The CUTLASS int8 race, deferred until after the first image (``diffusion_int8_gemm._plan_or_defer``).

A load with no stored race verdict for some weight shape used to race them before the first image (22-26 s on an
L4, plus 7-8 s of row-bucket races inside the first render). Those shapes now run the probed Triton int8 GEMM, which
passes the same bit-exact probe against the same eager epilogue, and the race runs on a background thread once a
render has ended and Studio has been idle for ``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_IDLE_S`` seconds. It races one
weight shape at a time; a render arriving meanwhile waits only for the shape in flight, and the rest wait for the
next idle spell. Verdicts persist exactly as a load-time race's, so later processes race nothing. Each shape that
wins is published before a waiting render is let in, and that render drops its CUDA graphs so it re-records them on
the winning kernels.

A never-idle client still converges: each render's end races ``PER_RENDER_ENV`` (default 1; 0 = idle spells only).
The CUTLASS race of an image load instead runs eagerly (``eager``, quick races ``cut.QUICK_RACE_ENV``): its units start
as soon as a render has ended (no idle threshold, no quota), give way to the next render as idle-spell units do, and keep
the race points they finished (``_cutlass_plan``). The render after the first image waits for them once, at most
``FIRST_WAIT_ENV`` seconds from the first image's end (default 4: FLUX.3 klein's quick race and tile probe take ~3 s on
an L4); a back-to-back HTTP client's ~0.14 s gaps alone finished the race only after 13 renders. Past the budget the
rest runs between renders. A unit that gave way ``_PACE_YIELDS`` times in a row paces the job: each later render waits
for one more of its units to finish and never cuts it (a cut unit starts its point over, and a 16384-row point, timed
sustained, can outlast any budget), so the race ends within about one render per shape under any load and no render
waits longer than one shape (on an RTX 4090 the eager units of #21598 gave way at every one of 12 back-to-back renders
and never finished). Its winners re-record CUDA graphs once, after its last shape. One quota shape per render (#21047)
made renders 2-7 wait 2.0-3.9 s each on A100-40 (FLUX.2 klein 4B INT8: 0.66x the reference UI over 13 renders).
An image load's 16384-row point (calls of 8192+ rows: a request of several images) is not part of that race: it runs
in idle spells (``huge_later``, ``HUGE_LATER_ENV``) and gives way to every render there.
A client that never pauses pays its GPU time either way: after ``HUGE_PACE_AFTER_ENV`` renders with no shape finished
(and the eager race and render check done) it runs one shape per render, each to the end, as main's eager race did.

A unit running in an idle spell gives way to a render that arrives (``RACE_IDLE_ENV``, default on): it stops at its next
timing check (``cut.time_us`` / ``cut.time_sustained_us`` / ``cut.time_round_us`` check about every 25-50 ms of GPU
work), nothing of the stopped race is published or stored, and it runs again in a later idle spell. Back-to-back
renders keep the schedule above unchanged: a render's own quota unit still runs to the end. ``RACE_IDLE_ENV=0``: only
16384-row units (``HUGE_IDLE_ENV``) give way, and the whole-step check ignores renders after ``_STEP_YIELDS`` tries.

Only image loads arm it (``allow``); each arm is an owner, and its queued shapes and finalizer belong to it
(``cancel(owner = ...)`` on a failed load, ``cancel()`` on unload). ``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER=0`` races at
load, as before."""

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
# back-to-back renders with no 16384-row shape finished in an idle spell before that race runs one shape per render.
# A client that never pauses pays the race's GPU time either way (A100-40, one request of 4 images: 3-6 shapes of
# ~4 s); each render on Triton at 8192+ rows meanwhile cost 2.4% (FLUX.2 klein 4B) / 2.9% (Qwen-Image-2.1). At 6 the
# whole 41-request run was 1.2% slower than main (FLUX.2 klein 4B): pace almost at once, unless an idle spell ran it.
_HUGE_PACE_AFTER = 2
RENDER_CHECK_ENV = "UNSLOTH_DIFFUSION_INT8_CUTLASS_RENDER_CHECK"
# render check (``verify``): renders timed per side, renders the release may wait for its Triton side, margin to keep
_CHECK_RENDERS = 2
_CHECK_HOLD_MAX = 4
_CHECK_MARGIN = 0.005
_FIRST_WAIT_S = 4.0
# consecutive give-ways of an eager job's units before each render waits for one of them
_PACE_YIELDS = 2
_FIRST_WAIT_MAX_S = 60.0
# Covers the route saving the image and a back-to-back client's next request.
_IDLE_S = 2.0
_IDLE_MAX_S = 600.0
# 0 = never drain into a back-to-back render: one took 72.8 s on A100-40GB (13.5 s warm).
_MAX_RENDERS = 0
_PER_RENDER = 1
_WAIT_MAX_S = 600.0
_WAIT_POLL_S = 0.1
_RETRY_S = 0.5
_CANCEL_WAIT_S = 60.0

# Set by image load/render to the arming owner; None = not armed; video keeps racing at load.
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
    """The owner (one per ``arm``) the shapes deferred in this context are queued under; None = not armed."""
    return _ALLOWED.get()


def arm() -> Any:
    return _ALLOWED.set(next(_OWNERS))


def disarm(token: Any) -> None:
    _ALLOWED.reset(token)


@contextlib.contextmanager
def allow():
    token = arm()
    try:
        yield
    finally:
        disarm(token)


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
    """Whether 16384-row races run only in idle spells (as a render's quota unit, each made the next render wait)."""
    raw = (os.environ.get(HUGE_IDLE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def huge_later() -> bool:
    """An image load's 16384-row race point waits for an idle spell (``diffusion_int8_gemm._huge_later``, an idle-only
    unit that gives way to every render) even once a call of 8192+ rows needed it. Raced in the load's eager race, it
    made a back-to-back client of 4-image requests (16-18k rows a call at 1024^2) wait 3-5 s at most renders on an L4:
    timed sustained and paired, its point ran ~4 s a shape, longer than any gap between renders. Until it runs those
    calls stay on the Triton kernel (same output). False with ``HUGE_LATER_ENV=0``, ``HUGE_IDLE_ENV=0`` or the eager
    schedule off (``eager``'s switches): the load's race takes the point once a call needed it, as before."""
    raw = (os.environ.get(HUGE_LATER_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no") or not huge_idle():
        return False
    try:
        from . import diffusion_int8_cutlass as cut
        return bool(cut.quick_race_enabled() and race_idle() and per_render())
    except Exception:  # noqa: BLE001
        return False


def huge_pace_after() -> int:
    """Renders an idle-only 16384-row race waits for an idle spell before it runs one shape per render, each run to
    the end, so a client that never pauses still gets its winners (``HUGE_PACE_AFTER_ENV``; 0 = idle spells only)."""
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
    if value != value:  # NaN
        value = _FIRST_WAIT_S
    return max(0.0, min(_FIRST_WAIT_MAX_S, value))


def race_idle() -> bool:
    """Whether every idle-spell unit gives way to a render (``unit_stop``), not only the 16384-row ones."""
    raw = (os.environ.get(RACE_IDLE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def idle_seconds() -> float:
    raw = (os.environ.get(IDLE_ENV) or "").strip()
    try:
        value = float(raw) if raw else _IDLE_S
    except ValueError:
        value = _IDLE_S
    if value != value:  # NaN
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
        # its units start right after a render ends and give way to the next one (``eager``)
        self.eager = False
        # the render after the first image already waited for it (``first_wait_seconds``)
        self.waited = False
        # units that gave way to a render in a row; past ``_PACE_YIELDS`` the job is ``paced``
        self.gave_way = 0
        self.paced = False
        # units that ran to the end
        self.finished = 0
        # idle-only job: runs one unit per render (quota, never cut) once this many renders ended back to back with
        # none of its units finished (0 = never; ``schedule``'s ``pace_after``)
        self.pace_after = 0
        self.idle_renders = 0
        self.owner = owner
        self.drain = drain
        # idle-only job: becomes a drain job once this many renders ran back to back with it pending (0 = never)
        self.promote_after = promote_after
        # callables, one weight shape each: False = retried after _RETRY_S, an int = shapes whose winner it published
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
    "active": 0,  # renders under way
    "last_end": None,  # perf_counter of the last render's end
    "rendered": False,  # a render ended since the jobs were scheduled
    "running": False,  # a unit or a finalizer is running now
    "job": None,  # the job that unit / finalizer belongs to
    "refresh": False,  # winners landed since the last render began: it re-records its graphs
    "thread": None,
    "busy": None,  # extra idle check (a background compile running)
    "ended": 0,  # back-to-back outermost renders with the race pending
    "drain": False,  # run the race now, idle or not
    "retry_at": 0.0,
    "gave_up": False,  # hit _WAIT_MAX_S: no more waits for this load
    "quota": 0,  # shapes the last render's end owes: the next render waits for them
    "quota_wait": False,
    "trickle": False,  # the running unit is a quota unit, not an idle-spell one
    "staged": False,
    "again": False,  # the next re-record is followed by one more (``_finish`` of a paced 16384-row race)
    "huge_won": False,  # an idle-spell 16384-row win waits for its job's last shape to re-record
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
    "yields": 0,  # idle-spell units that gave way to a render
    "max_wait_ms": 0.0,  # longest wait of a render on the race
    "error": None,
}


def status() -> dict:
    with _COND:
        out = dict(_STATUS)
        out["pending_units"] = sum(len(j.units) for j in _JOBS.values())
        out["running"] = bool(_STATE["running"])
    return out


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
) -> None:
    """Queue ``units`` (one weight shape each) for card ``index`` under ``owner`` (default: this context's
    ``current_owner``); ``before()`` runs once ahead of them, ``after()`` once they are done (not after a cancel).
    ``drain = False``: idle spells only, until ``promote_after`` (> 0) renders ran back to back with it pending, or
    ``pace_after`` (> 0) renders ended with none of its units finished (``huge_pace_after``)."""
    if owner is None:
        owner = current_owner() or 0
    # a paced idle job (the 16384-row race) never shares a job with other idle-only units (the step check's pairs
    # must never run on the render quota)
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
            job.units.append(before)
        elif after is not job.after:
            job.after = _chain(job.after, after)
        job.units.extend(units)
        job.n_shapes += len(units)
        if _STATUS["state"] not in ("pending", "running"):
            _STATUS.update(scheduled_at = time.time(), started_at = None, shapes = 0, raced = 0, won = 0)
            _STATE["ended"] = 0
            _STATE["gave_up"] = False
        _STATUS.update(state = "pending", done_at = None, error = None)
        _STATUS["shapes"] += len(units)
        _COND.notify_all()


def eager(index: Any, owner: Any = None) -> bool:
    """Run the job of ``index`` / ``owner`` (default: this context's) eagerly: idle-spell units with no idle threshold
    and no render quota, so no render waits on it (a unit in flight stops at its next timing check). False (and the
    job keeps its schedule) with ``cut.QUICK_RACE_ENV=0``, ``RACE_IDLE_ENV=0`` or ``PER_RENDER_ENV=0`` (idle spells only)."""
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
    """Caller holds ``_COND``: an eager job is still queued, finalizer included (its winners stay staged until the
    finalizer applied the stored step vetoes), the render check (``verify``) still times renders on Triton, or the
    image load's paced 16384-row race is left (``_paced_left``)."""
    return any(job.eager for job in _JOBS.values()) or _check_holds() or _paced_left()


def _paced_left() -> bool:
    """Caller holds ``_COND``: the 16384-row race main's eager race took (``huge_pace_after``) is still queued. Its
    winners and the eager race's re-record the graphs once, together, and the render check judges them together, as
    on main: released apart they cost one more re-record each (A100-40, FLUX.2 klein 4B batch 4 with 8 s pauses: 3
    re-records against main's 1, 3.9% slower over 10 requests). Bounded: it paces after ``huge_pace_after`` renders."""
    return not _STATE["gave_up"] and any(job.pace_after for job in _JOBS.values())


def render_check_enabled() -> bool:
    raw = (os.environ.get(RENDER_CHECK_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


# The render check of an eager race's winners: renders of one kind (``render_begin``'s ``key``) timed on the Triton
# kernel, then on the winners once their CUDA graphs re-recorded; ``fn(keep, triton_s, cutlass_s)`` once.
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
    "c_seen": 0,  # renders ended in phase "c" (a paced 16384-row race waits at most this bound for the verdict)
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
    """Arm the render check of the eager race just scheduled: its winners are released only after ``_CHECK_RENDERS``
    renders of one kind ran on the Triton kernel (at most ``_CHECK_HOLD_MAX`` renders past the race), and sent back
    only if ``_CHECK_RENDERS`` renders of that kind on them run slower. Per-shape timings (short or sustained) picked tiles
    an RTX 4090 ran slower inside the render: FLUX.2 klein 4B INT8 0.615 s per image on Triton, 0.77-0.83 s on the
    quick race's winners, 0.715 s on the full race's. False with ``RENDER_CHECK_ENV=0``."""
    if not render_check_enabled():
        return False
    owner = current_owner() or 0
    with _COND:
        # a layer-split load arms one check per card: one render times them all, its verdict goes to each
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
    """Caller holds ``_COND``: the render check times its CUTLASS side now (bounded like its Triton side's hold)."""
    return bool(
        _CHECK["on"]
        and _CHECK["phase"] == "c"
        and _CHECK["c_seen"] < _CHECK_HOLD_MAX + _CHECK_RENDERS
    )


def _check_holds() -> bool:
    """Caller holds ``_COND``: staged winners wait for the Triton side of the render check."""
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
    """Caller holds ``_COND``, outermost render end: time it; returns (fns, keep, triton_s, cutlass_s) once decided."""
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
        _CHECK["held"] += 1  # the race is done and its release waited for this render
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
        key = (key, variant)  # what the render did beyond its kind (prompts it had to encode)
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
    # only clearly slower winners go back: a tie (or a Triton side a fresh dispatch ran on them) keeps them, as main
    return fns, c_s <= t_s * (1.0 + _CHECK_MARGIN), t_s, c_s


def _first_wait_job() -> Optional[_Job]:
    """Caller holds ``_COND``: the eager job the next render waits for once (a render has ended since it was queued)."""
    if not _STATE["rendered"] or not first_wait_seconds():
        return None
    return next((j for j in _JOBS.values() if j.eager and not j.waited and _has_work(j)), None)


def _has_work(job: _Job) -> bool:
    """Caller holds ``_COND``: ``job`` has units queued or one running (a unit starts as soon as a render ends)."""
    return bool(job.units) or (_STATE["job"] is job and _STATE["running"])


def _paced_job() -> Optional[_Job]:
    """Caller holds ``_COND``: an eager job whose units kept giving way (``_PACE_YIELDS``) and still has units."""
    if not first_wait_seconds():
        return None
    return next((j for j in _JOBS.values() if j.eager and j.paced and _has_work(j)), None)


def _held_off(job: _Job) -> bool:
    """Caller holds ``_COND``: the worker will not start ``job``'s next unit (a background compile, ``_busy``), so a
    render waiting for it would wait out its whole budget for nothing."""
    return not (_STATE["running"] and _STATE["job"] is job) and _busy()


def _job_left(job: _Job) -> bool:
    """Caller holds ``_COND``: ``job`` has units or its finalizer queued, or one of them running."""
    return any(j is job for j in _JOBS.values()) or _STATE["job"] is job


def _eager_jobs() -> bool:
    """Caller holds ``_COND``: an eager job is queued (units or its finalizer)."""
    return any(job.eager for job in _JOBS.values())


def _chain(first: Callable, then: Callable) -> Callable:
    def after() -> Any:
        try:
            first()
        finally:
            then()

    return after


def _drain_jobs() -> bool:
    """Caller holds ``_COND``."""
    return any(job.drain for job in _JOBS.values())


def _quota_units() -> bool:
    """Caller holds ``_COND``: a drain job is left, finalizer included (it applies the stored step vetoes)."""
    return any(job.drain for job in _JOBS.values())


def _starved() -> bool:
    """Run the race now: ``max_renders`` back-to-back renders passed. Never during a background compile."""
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
    """Caller holds ``_COND``; returns the log line's args."""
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
    """A render starts: waits for a unit in flight, or the whole race if ``_starved``, until ``cancel`` or
    ``_WAIT_MAX_S``. Returns True once if winners landed since the last render began (re-record CUDA graphs).
    ``key``: the render's kind for the render check (``verify``; None = not timed, e.g. no CUDA graphs)."""
    drained = None
    gave_up = False
    entered = time.perf_counter()
    first_waited = False
    paced_waited = False
    with _COND:
        job = _first_wait_job() if not _STATE["active"] else None
        paced = _paced_job() if job is None and not _STATE["active"] else None
        if paced is not None:
            # a starved race: this render waits for one more of its units to finish, never cutting it (a unit cut at a
            # budget starts its point over: a 16384-row point, timed sustained, can outlast any budget and never end).
            # The wait is at most one unit, as a quota unit's on main; ``_FIRST_WAIT_MAX_S`` only guards a hung unit.
            target = paced.finished + 1
            budget = entered + _FIRST_WAIT_MAX_S
            while (
                _job_left(paced)
                and not _held_off(paced)
                and paced.finished < target
                and time.perf_counter() < budget
                and not (cancel is not None and cancel.is_set())
            ):
                paced_waited = True
                _COND.wait(min(_WAIT_POLL_S, max(0.0, budget - time.perf_counter())))
        if job is not None:
            # still idle to the race: its units run on and do not give way until it ends or the budget does
            job.waited = True
            budget = (_STATE["last_end"] or entered) + first_wait_seconds()
            while (
                _job_left(job)
                and not _held_off(job)
                and time.perf_counter() < budget
                and not (cancel is not None and cancel.is_set())
            ):
                first_waited = True
                _COND.wait(min(_WAIT_POLL_S, max(0.0, budget - time.perf_counter())))
        _STATE["active"] += 1
        # an idle-spell unit in flight stops at its next timing check (``unit_stop``); a quota unit runs to the end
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
        if _STATE["active"] == 1 and (_STATE["drain"] or _starved()):
            # nested passes (hires, Detailer) never drain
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
            # a quota unit held off past the deadline (no unit in flight) gives up like a drain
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
            refresh, _STATE["refresh"] = _STATE["refresh"], False
            if refresh and _STATE.get("again"):
                _STATE["again"] = False
                # this render re-records; the next one again
                _AFTER_RENDER.append((None, request_refresh))
            if _CHECK["on"]:
                if refresh and _CHECK["phase"] == "t" and not _eager_left():
                    _CHECK["phase"] = (
                        "c"  # this render re-records on the released winners: the next ones are timed
                    )
                # not timed: the load's first render (compiles, records graphs), one that re-records them, one that
                # starts with a background compile running (it waits for / pauses it) or a race unit in flight
                compiling = _busy()
                if compiling and _CHECK["phase"] == "t":
                    _CHECK["t"].clear()  # renders before a background compile ran another program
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


# (owner, fn)
_AFTER_RENDER: list = []


def after_render(fn: Callable[[], Any], owner: Any = None) -> None:
    """Run ``fn()`` once at the next outermost render end, while the render still counts as active."""
    with _COND:
        _AFTER_RENDER.append((owner if owner is not None else (current_owner() or 0), fn))


def request_refresh() -> None:
    """The next render re-records its CUDA graphs; a quota unit defers that to the last shape or an idle spell."""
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
    """A render ended: the race may start once idle (``idle_seconds``), or now if ``_starved``. ``timed=False``: it
    was cancelled or failed, no sample for the render check; ``variant``: compared only with renders of the same
    one."""
    drained = None
    hooks: list = []
    checked = None
    paced_now: list = []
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
                _STATE["staged"], _STATE["refresh"] = (
                    False,
                    True,
                )  # the render check's Triton side is done
        if _STATE["active"] <= 1 and _AFTER_RENDER:
            hooks, _AFTER_RENDER[:] = [fn for _o, fn in _AFTER_RENDER], []
    for fn in hooks:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - a hook never fails the render
            _STATUS["error"] = f"{type(exc).__name__}: {exc}"
    with _COND:
        _STATE["active"] = max(0, _STATE["active"] - 1)
        _STATE["last_end"] = time.perf_counter()
        _STATE["rendered"] = True
        if busy is not None:
            _STATE["busy"] = busy
        if _JOBS and not _STATE["active"]:
            _STATE["ended"] += 1
            # the render check timing its CUTLASS side (a paced wait there skewed it into sending A100 winners back,
            # 2.190 vs 2.174 s). Its Triton side may pace: those winners stay staged with the eager race's, and the
            # check judges them all together once the race is done, as main's did (waiting for the verdict first
            # left Qwen-Image-2.1 batch 4 on Triton at 8192+ rows for 9 renders, 0.5% slower over 41 requests)
            check_on = _check_timing()
            eager_left, busy_now, gave_up = _eager_jobs(), _busy(), _STATE["gave_up"]
            for job in _JOBS.values():
                if not job.drain and 0 < job.promote_after <= _STATE["ended"]:
                    job.drain = True  # a never-idle client still converges
                # counted once the eager race and the render check are done, outside a background compile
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
                        job.drain = True  # one unit per render from now on, each run to the end
                        paced_now.append(job)
            if _starved():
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
    """``cut.race_stop`` predicate of one idle-spell unit: ``idle_unit_should_yield`` (never during an opt-in drain,
    whose render waits for the race), remembering that it fired."""

    __slots__ = ("fired",)

    def __init__(self) -> None:
        self.fired = False

    def __call__(self) -> bool:
        if _STATE["drain"] or not idle_unit_should_yield():
            return False
        if not self.fired:
            self.fired = True
            job = _STATE["job"]
            if job is None or not job.cancelled:  # an unload's stop is no yield
                with _COND:
                    _STATUS["yields"] += 1
        return True


def unit_stop() -> Optional[_UnitStop]:
    """The running unit's stop (``cut.race_stop``): idle-spell units under ``race_idle``. None for a render's quota
    unit or a drain, which its render waits for: they run to the end and time exactly as before (a stop adds syncs
    inside the sustained timings)."""
    if not race_idle() or _STATE["trickle"] or _STATE["drain"]:
        return None
    return _UnitStop()


def rendering() -> bool:
    """A render is between ``render_begin`` and ``render_end`` (its waits included)."""
    with _COND:
        return _STATE["active"] > 0


def huge_unit_should_yield() -> bool:
    """A 16384-row race unit's stop: a paced one (``huge_pace_after``) runs to the end whatever started it (a cut one
    starts over: on the render quota or an opt-in drain it would never finish); else ``idle_unit_should_yield``."""
    job = _STATE["job"]
    if job is not None and job.pace_after and job.drain and not job.cancelled:
        return False
    return idle_unit_should_yield()


def idle_unit_should_yield() -> bool:
    """Idle units yield to a render that began or a cancel; a quota unit never does: its render waits on it."""
    job = _STATE["job"]
    if job is not None and job.cancelled:
        return True
    return bool(_STATE["active"]) and not _STATE["trickle"]


def should_yield(renders: bool = True) -> bool:
    job = _STATE["job"]
    return (renders and bool(_STATE["active"])) or (job is not None and job.cancelled)


def _ensure_worker() -> None:
    """Caller holds ``_COND``."""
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
    """Seconds until the race may run (0 = now), None = wait for a notify (a render is under way)."""
    if _STATE["drain"] and _drain_jobs():
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    if _STATE["quota_wait"] and _STATE["quota"] > 0 and _drain_jobs():
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    if _STATE["active"] or not _STATE["rendered"]:
        return None
    if _busy():
        return 1.0
    if _eager_jobs():
        # an eager job runs as soon as a render ended (a yielded unit retries after ``_RETRY_S``)
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    since = time.perf_counter() - (_STATE["last_end"] or 0.0)
    left = max(0.0, idle_seconds() - since)
    if left and _STATE["quota"] > 0 and _drain_jobs():
        return max(0.0, _STATE["retry_at"] - time.perf_counter())
    return left


def _eager_ready() -> bool:
    """Caller holds ``_COND``: an eager job has a unit to run now (retries of a yielded unit wait ``_RETRY_S``)."""
    return _eager_jobs() and time.perf_counter() >= _STATE["retry_at"]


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
                    # an idle spell: the paced 16384-row race first (a finished shape keeps it off the render quota)
                    key = next((k for k, j in _JOBS.items() if j.pace_after and not j.eager), key)
                if (
                    not (_STATE["drain"] or trickle)
                    and not _JOBS[key].eager
                    and _eager_ready()
                    and time.perf_counter() - (_STATE["last_end"] or 0.0) < idle_seconds()
                ):
                    # inside the idle threshold only an eager job may run
                    key = next(k for k, j in _JOBS.items() if j.eager)
                job = _JOBS[key]
                if not job.units:
                    _JOBS.pop(key)
                    unit = None
                    if trickle and job.drain and _STATE["quota"] > 0:
                        _STATE["quota"] -= 1  # the finalizer closes the quota its last unit opened
                else:
                    unit = job.units.pop(0)
                    # the last unit's quota passes to the finalizer, so a waiting render sees the vetoes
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
                _STATE["trickle"] = trickle
                if not trickle and _STATE["staged"] and not job.eager and not _eager_left():
                    _STATE["staged"], _STATE["refresh"] = False, True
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
                _STATE["trickle"] = False
                if job.pace_after and unit is not job.before and result is not False:
                    job.idle_renders = 0  # an idle spell finished a shape: the client does pause
                if job.eager and unit is not job.before:
                    if result is False and _STATUS["yields"] != yields:
                        job.gave_way += 1
                        job.paced = job.paced or job.gave_way >= _PACE_YIELDS
                    elif result is not False:
                        job.gave_way = 0
                        job.finished += 1
                if not job.cancelled:
                    if result is False:
                        job.units.insert(0, unit)
                        if owed:
                            _STATE["quota"] += 1  # not raced: the retry keeps this render's quota
                        if trickle and unit is not job.before:
                            _STATUS["trickled"] -= 1
                        if not trickle:
                            _STATE["last_end"] = time.perf_counter() - idle_seconds() + _RETRY_S
                        # an eager unit that gave way runs again as soon as that render ends
                        yielded = job.eager and _STATUS["yields"] != yields
                        _STATE["retry_at"] = time.perf_counter() + (0.0 if yielded else _RETRY_S)
                    else:
                        if unit is not job.before:
                            _STATUS["raced"] += 1
                        won = result if type(result) is int and result > 0 else 0
                        if won:
                            # Published with the winner, before a render waiting on this unit is let in.
                            job.won += won
                            _STATUS["won"] += won
                            if job.eager and _CHECK["on"]:
                                _CHECK["won"] += won
                            # winners still held back (the eager race's finalizer or the render check's Triton
                            # side): this one waits with them, or the re-record would time Triton renders on CUTLASS
                            if trickle or job.eager or _STATE["staged"]:
                                _STATE["staged"] = True
                            elif job.pace_after and job.units:
                                # an idle-spell 16384-row win: the graphs re-record once, after the job's last shape
                                # (one re-record per shape cost ~0.6 s each on A100-40)
                                _STATE["huge_won"] = True
                            else:
                                _STATE["refresh"] = True
                    if _STATE["staged"] and not _quota_units() and not _eager_left():
                        _STATE["staged"], _STATE["refresh"] = False, True
                _COND.notify_all()
    finally:
        with _COND:
            _STATE["thread"] = None
            _STATE["running"] = False
            _STATE["job"] = None
            _STATE["trickle"] = False
            if _JOBS and _STATE["rendered"]:
                # a job queued while this thread was leaving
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
                # left on, a later refresh would time renders against these Triton samples and judge the plan
                _check_clear()
            if _STATE["staged"] and not _quota_units() and not _eager_left():
                _STATE["staged"], _STATE["refresh"] = False, True
            if job.pace_after and _STATE["huge_won"]:
                _STATE["huge_won"] = False
                if not cancelled:
                    if _STATE["staged"]:
                        pass  # released with the staged winners
                    else:
                        _STATE["refresh"] = True
            if job.pace_after and job.won and not cancelled and not _CHECK["on"]:
                # graphs recorded at the render that switches kernels run slower than ones recorded a render later
                # (A100-40: 0.550 vs 0.535 s, FLUX.2 klein 4B; Qwen-Image-2.1 batch 4 16.03 vs 15.98 s): record again
                # after that render, as the render check's keep verdict does for the eager race's winners
                _STATE["again"] = True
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
    """Drop the queued units of ``owner`` (a failed load), or every one (None: unload / a new load); waits for a unit
    or finalizer of theirs in flight so no race outlives the weights, and none of theirs publishes afterwards."""
    with _COND:
        mine = lambda job: owner is None or job.owner == owner  # noqa: E731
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
            _STATE["quota"] = 0
            _STATE["quota_wait"] = False
            _STATE["rendered"] = False
            _STATE["busy"] = None
            _STATE["ended"] = 0
            _STATE["drain"] = False
            _STATE["gave_up"] = False
            _STATE["again"] = False
            _STATE["huge_won"] = False
        elif _STATE["staged"] and not _quota_units() and not _eager_left():
            _STATE["staged"], _STATE["refresh"] = False, True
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
            trickle = False,
            staged = False,
            again = False,
            huge_won = False,
        )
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
            max_wait_ms = 0.0,
            error = None,
        )
