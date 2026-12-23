# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The batch race (diffusion_batch_race) run by Studio itself, in idle time, once per load and shape.

The owner's ``POST /images/batching/race`` is the only other way to get a measured batching verdict, so most installs
never had one. After an image load, once its first render has ended and Studio has stayed idle for
``UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE_IDLE_S`` seconds (no render, no non-GET request in flight or moving, no
deferred CUTLASS work, no background compile), this races the load's default shape (1024x1024, the model's default
steps and guidance) at the batch sizes the engine admits, the on-device quality check included.

It never runs on a user's request: any non-GET request (``diffusion_gc_settle`` work tracking) or generation-slot
entry preempts it. Its render in flight is cancelled at the next denoise step, the size under way stores nothing, and
it resumes in a later idle spell at the sizes still unmeasured. Verdicts persist in the race's own store, keyed by card,
driver, toolchain and kernel sources, so later loads skip it and a version change races again. A batch call that
would stream resident weights, release CUDA graphs or tile the VAE is refused before it runs (``memory_guard``).

Bounded on slow cards: from a measured single-image step (a user's render, else the race's own first one) it estimates
each batched step and the whole race; a size whose step would exceed ``..._MAX_STEP_S`` is not raced, and a race over
``..._MAX_S`` (estimated or spent) stops with "not measured" and a cooldown for that card and load. Its cached CUDA memory is
released whenever it rests between idle spells.

``UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE=0`` turns it off; so does ``UNSLOTH_STUDIO_IMAGE_BATCH_MAX=1``."""

from __future__ import annotations

import contextlib
import contextvars
import os
import threading
import time
import weakref
from typing import Any, Callable, Optional

ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE"
IDLE_ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE_IDLE_S"
# Long enough that an interactive user reading a result rarely meets a race; a meeting costs its steps in flight.
_IDLE_S = 30.0
_IDLE_MAX_S = 3600.0
# A race that failed for a reason other than a request (configuration changed under it) waits this long again.
_RETRY_S = 60.0
MAX_S_ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE_MAX_S"
MAX_STEP_ENV = "UNSLOTH_STUDIO_IMAGE_BATCH_IDLE_RACE_MAX_STEP_S"
# A request meeting the race waits for its steps already on the GPU (up to two; 2x T4: 1024x1024 at 1.2 s/step
# cost a request ~1.3 s), so only cards where a batched race step is short race at all.
_MAX_STEP_S = 0.5
_MAX_S = 600.0
_COOLDOWN_S = 24 * 3600.0
# A preempted race's cache is released this long after the request that stopped it, not under it.
_RELEASE_QUIET_S = 1.0
# Per size k: an untimed solo + each batched arm, then 5 rounds of k solos + each arm; batched step ~ k solo steps.
_REPEATS = 5
_ARMS = 2


class Preempted(Exception):
    """Raised from a race render's step callback once a request arrived: the render stops without its VAE decode."""


_RACING: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_batch_idle_race", default = False
)

# Swapped by tests for a fake clock; tests also stop ``arm`` from starting the worker thread.
_clock: Callable[[], float] = time.monotonic
_AUTOSTART = [True]


def enabled() -> bool:
    raw = (os.environ.get(ENV) or "").strip().lower()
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


_COMPILES: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_idle_render_compiles", default = False
)


def may_compile() -> bool:
    """The idle render under way is there to compile (``idle_render``); the race's own renders never do."""
    return bool(_COMPILES.get())


_STEPS_LEFT: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "unsloth_idle_render_steps", default = None
)


def step_ended() -> None:
    """A denoise step of this thread's render ended: an idle render with a step limit stops here once it reached it."""
    left = _STEPS_LEFT.get()
    if left is not None:
        left[0] -= 1
        if left[0] <= 0:
            raise Preempted()


@contextlib.contextmanager
def idle_render(steps: Optional[list] = None):
    """One idle render that is not the race's (``diffusion_bg_compile.after_load``): it is stopped by a request, counts
    as no user activity and may compile. Yields ``stopped()``, or None when a render, a request or the race is there.
    ``steps``: a one-item list, the denoise steps to run, counted down in place."""
    with _COND:
        busy = bool(_STATE["active"] or _STATE["running"] or _work_in_flight())
        if not busy:
            _PREEMPT.clear()
            _STATE["running"] = True
            started = _clock()
    if busy:
        yield None
        return

    def stopped() -> bool:
        last = _STATE["last_activity"]
        return _PREEMPT.is_set() or (last is not None and last > started)

    tokens = _RACING.set(True), _COMPILES.set(True), _STEPS_LEFT.set(steps)
    try:
        yield stopped
    finally:
        _STEPS_LEFT.reset(tokens[2])
        _COMPILES.reset(tokens[1])
        _RACING.reset(tokens[0])
        with _COND:
            _STATE["running"] = False
            _PREEMPT.clear()
            _RENDERS.clear()
            _COND.notify_all()


def racing() -> bool:
    """True on the idle race's own thread: its renders neither preempt it nor count as user activity."""
    return bool(_RACING.get())


class _Job:
    __slots__ = (
        "backend",
        "token",
        "state_id",
        "rendered",
        "done",
        "retry_at",
        "logger",
        "decided_at",
        "spent",
        "budget",
        "replan",
        "leftover",
    )

    def __init__(self, backend: Any, state: Any, logger: Any) -> None:
        self.backend = weakref.ref(backend)
        self.token = getattr(backend, "_load_token", None)
        # The id, not the state: a reference would keep an unloaded model's weights alive.
        self.state_id = id(state)
        self.rendered = 0
        self.done = False
        self.retry_at = 0.0
        self.logger = logger
        # _clock() of the poll that found Studio idle: a request after it aborts the race, even before it started.
        self.decided_at: Optional[float] = None
        # Seconds raced across idle spells, and the not-measured reason that stopped the race (``_over_budget``).
        self.spent = 0.0
        self.budget: Optional[str] = None
        self.replan = False
        # Sizes the time budget left out: reported as not measured when the raced ones finish.
        self.leftover: tuple = ()

    def current(self) -> Optional[Any]:
        """The backend while this job's load is still the loaded one, else None."""
        backend = self.backend()
        if backend is None:
            return None
        state = getattr(backend, "_state", None)
        if state is None or id(state) != self.state_id:
            return None
        if getattr(backend, "_load_token", None) != self.token:
            return None
        return backend


_COND = threading.Condition(threading.Lock())
_JOB: list = [None]
_STATE: dict = {
    "active": 0,  # user renders under way
    "last_activity": None,  # _clock() of the last request start / end or render end
    "running": False,
    "thread": None,
    "step": None,  # (seconds per step, pixels) of the latest finished single-image render
    "canvases": set(),  # (width, height, prompt layout) of this load's finished single-image renders
    "release_owed": False,
    "release_retry_at": 0.0,
}
_PREEMPT = threading.Event()
# Cancel events of the race's renders in flight (``track``): a preempt sets them, so the render stops at its next step.
_RENDERS: set = set()
_STATUS: dict = {
    "state": "none",  # none / pending / running / measured / skipped
    "reason": None,
    "sizes": [],
    "shape": None,
    "aborts": 0,
    "runs": 0,
    "started_at": None,
    "done_at": None,
    "error": None,
}
# (card, load key, shape key) -> (state, reason, sizes) of a race run to the end in this process: sizes refused for
# memory or skipped store no verdict, so a reload of the same load would otherwise race them again.
_DONE: dict = {}
# (card, load) -> _clock() until which a race that was not measured (too slow) is not tried again.
_COOLDOWN: dict = {}


def _env_float(name: str, default: float) -> float:
    try:
        value = float((os.environ.get(name) or "").strip() or default)
    except ValueError:
        return default
    return default if value != value or value <= 0 else value


def max_seconds() -> float:
    return _env_float(MAX_S_ENV, _MAX_S)


def max_step_seconds() -> float:
    return _env_float(MAX_STEP_ENV, _MAX_STEP_S)


def note_step(
    seconds: float,
    width: int,
    height: int,
    layout: Any = None,
    warm: bool = True,
) -> None:
    """A single-image render finished its steps at ``seconds`` per step (first step excluded) on a width x height;
    ``layout`` = its coalesce key. ``warm`` False (it recorded a graph or compiled) leaves the canvas unserved."""
    try:
        seconds, width, height = float(seconds), int(width), int(height)
    except (TypeError, ValueError):
        return
    if seconds > 0 and width > 0 and height > 0:
        with _COND:
            _STATE["step"] = (seconds, width * height)
            if warm and not racing():
                _STATE["canvases"].add((width, height, _layout_token(layout)))


def served(
    width: int,
    height: int,
    layouts: Any = (None,),
) -> bool:
    """A user's single-image render already ran this canvas in every one of ``layouts`` on this load (compiled and
    captured that signature if it would)."""
    want = {(int(width), int(height), _layout_token(k)) for k in layouts}
    with _COND:
        return bool(want) and want <= _STATE["canvases"]


def _layout_token(layout: Any) -> Optional[str]:
    from .diffusion_batch_race import layout_token
    return layout_token(layout)


def budget(
    plan: dict,
    sizes: Any,
    step: Optional[tuple] = None,
) -> tuple:
    """``(sizes to race, estimated seconds for them, reason or None)`` from the measured step: the smallest sizes
    whose batched step and summed race time fit the caps; the reason only when not even the smallest fits. Every
    size and an unknown estimate when no step was measured yet."""
    step = _STATE["step"] if step is None else step
    sizes = tuple(int(k) for k in sizes)
    shape = plan.get("shape") or {}
    if not step or not shape:
        return sizes, None, None
    per_step = step[0] * (int(shape["width"]) * int(shape["height"])) / step[1]
    steps = int(shape.get("steps") or 1)
    cap = max_step_seconds()
    fits, total = [], 0.0
    for k in sorted(k for k in sizes if k * per_step <= cap):
        cost = steps * per_step * ((1 + _ARMS * k) + _REPEATS * (k + _ARMS * k))
        if total + cost > max_seconds():
            break
        fits.append(k)
        total += cost
    fits = tuple(fits)
    if not fits and not any(k * per_step <= cap for k in sizes):
        return (
            fits,
            total,
            (
                f"not measured: a batch-{min(sizes)} step would take about {min(sizes) * per_step:.1f} s here "
                f"(cap {cap:g} s, {MAX_STEP_ENV})"
            ),
        )
    if not fits:
        k = min(sizes)
        alone = steps * per_step * ((1 + _ARMS * k) + _REPEATS * (k + _ARMS * k))
        return (
            fits,
            alone,
            (
                f"not measured: racing batch {k} would take about {alone / 60:.0f} min here "
                f"(cap {max_seconds() / 60:g} min, {MAX_S_ENV})"
            ),
        )
    return fits, total, None


def status() -> dict:
    with _COND:
        out = dict(_STATUS)
        out["sizes"] = list(_STATUS["sizes"])
    out["label"] = label(out)
    return out


def label(found: dict) -> str:
    state = found.get("state")
    if state == "pending":
        return "batch race: pending idle"
    if state == "running":
        return "batch race: running"
    if state == "measured":
        sizes = ", ".join(str(k) for k in found.get("sizes") or ()) or "none"
        return f"batch race: measured ({sizes})"
    if state == "skipped":
        return f"batch race: skipped ({found.get('reason') or 'unknown'})"
    return "batch race: none"


def _set_status(
    state: str,
    reason: Optional[str] = None,
    **extra: Any,
) -> None:
    """Caller holds ``_COND``."""
    _STATUS["state"] = state
    _STATUS["reason"] = reason
    _STATUS.update(extra)


def arm(
    backend: Any,
    state: Any,
    logger: Any = None,
) -> None:
    """A load committed ``state``: race its default shape once its first render ended and Studio went idle."""
    with _COND:
        _preempt_locked()
        _JOB[0] = None
        _STATE["active"] = 0
        # Measurements belong to the load that made them.
        _STATE["step"] = None
        _STATE["canvases"] = set()
        _STATUS.update(
            aborts = 0, runs = 0, started_at = None, done_at = None, error = None, sizes = [], shape = None
        )
        if not enabled():
            _set_status("skipped", f"turned off ({ENV}=0)")
            return
        _JOB[0] = _Job(backend, state, logger)
        _set_status("pending", "waiting for the first image")
        if _AUTOSTART[0]:
            _ensure_worker()
        _COND.notify_all()


def disarm() -> None:
    """The load is going away: stop a race in flight (it holds no reference to the weights) and forget the job."""
    with _COND:
        _preempt_locked()
        _JOB[0] = None
        _STATE["active"] = 0
        _set_status("none")
        _COND.notify_all()


def activity() -> None:
    """A request arrived (any non-GET request, a generation-slot entry, a reserved turn): stop a race in flight now
    and restart the idle clock. A no-op on the race's own thread."""
    if racing():
        return
    with _COND:
        _STATE["last_activity"] = _clock()
        _preempt_locked()
        _COND.notify_all()


def work_changed(begin: bool) -> None:
    """``diffusion_gc_settle`` work tracking: a non-GET request started (``begin``) or ended."""
    if begin:
        activity()
        return
    if racing():
        return
    with _COND:
        _STATE["last_activity"] = _clock()
        _COND.notify_all()


def render_begin() -> None:
    if racing():
        return
    with _COND:
        _STATE["active"] += 1
        _STATE["last_activity"] = _clock()
        _preempt_locked()


def render_end() -> None:
    """An outermost user render ended (any workflow): the first one opens the race; each restarts the idle clock."""
    if racing():
        return
    with _COND:
        _STATE["active"] = max(0, _STATE["active"] - 1)
        _STATE["last_activity"] = _clock()
        job = _JOB[0]
        if job is not None and not _STATE["active"]:
            job.rendered += 1
            if _STATUS["state"] == "pending" and _STATUS["reason"] == "waiting for the first image":
                _STATUS["reason"] = "waiting for an idle spell"
        _COND.notify_all()


def track(cancel: Any) -> None:
    """A race render took the slot with ``cancel``: a preempt sets it. Set at once if a preempt already landed."""
    with _COND:
        _RENDERS.add(cancel)
        if _PREEMPT.is_set():
            cancel.set()


def tracked(cancel: Any) -> bool:
    """Whether ``cancel`` belongs to a render Studio started by itself, not to a user's."""
    with _COND:
        return cancel in _RENDERS


def untrack(cancel: Any) -> None:
    with _COND:
        _RENDERS.discard(cancel)


def _preempt_locked() -> None:
    if not _STATE["running"]:
        return
    _PREEMPT.set()
    for cancel in list(_RENDERS):
        try:
            cancel.set()
        except Exception:  # noqa: BLE001
            pass


def preempted() -> bool:
    return _PREEMPT.is_set()


def _work_in_flight() -> int:
    try:
        from .diffusion_gc_settle import work_in_flight
        return int(work_in_flight())
    except Exception:  # noqa: BLE001 - unknown: assume busy
        return 1


def _int8_defer_busy() -> bool:
    try:
        from . import diffusion_int8_cutlass_defer as defer

        # A pending refresh: the next render drops and re-records the graphs, so it is a user's, not the race's.
        return (
            bool(defer.pending()) or bool(defer.status().get("running")) or defer.refresh_pending()
        )
    except Exception:  # noqa: BLE001
        return False


def _backend_busy(backend: Any) -> bool:
    busy = getattr(backend, "_gc_settle_busy", None)
    try:
        if callable(busy) and busy():
            return True
    except Exception:  # noqa: BLE001 - unknown: busy
        return True
    compiling = getattr(backend, "_bg_compile_running", None)
    try:
        return bool(callable(compiling) and compiling())
    except Exception:  # noqa: BLE001
        return True


def poll(now: Optional[float] = None) -> tuple:
    """One scheduling decision: ``("idle", None)`` nothing to do, ``("wait", seconds | None)`` (None = until notified),
    ``("release", job)`` (free a stopped race's cached memory) or ``("run", job)``. Caller holds ``_COND``."""
    now = _clock() if now is None else now
    job = _JOB[0]
    if _STATE["release_owed"] and not _STATE["active"] and not _STATE["running"]:
        quiet = now - (_STATE["last_activity"] or now)
        if _work_in_flight():
            return ("wait", 1.0)
        retry = _STATE.get("release_retry_at", 0.0) - now
        if retry > 0:
            return ("wait", retry)
        if quiet >= _RELEASE_QUIET_S:
            return ("release", job)
        return ("wait", max(0.05, _RELEASE_QUIET_S - quiet))
    if job is None or job.done:
        return ("idle", None)
    backend = job.current()
    if backend is None:
        _JOB[0] = None
        _set_status("none")
        return ("idle", None)
    if not job.rendered or _STATE["active"] or _STATE["running"]:
        return ("wait", None)
    if _work_in_flight() or _backend_busy(backend) or _int8_defer_busy():
        return ("wait", 1.0)
    quiet_since = _STATE["last_activity"] or now
    left = max(idle_seconds() - (now - quiet_since), job.retry_at - now)
    if left > 0:
        return ("wait", left)
    job.decided_at = now
    return ("run", job)


def run_once(job: Any) -> dict:
    """Plan and run this job's race on the calling thread (the worker, or a test). Returns the status."""
    backend = job.current()
    if backend is None:
        with _COND:
            if _JOB[0] is job:
                _JOB[0] = None
                _set_status("none")
        return status()
    try:
        plan = backend.idle_batch_race_plan()
    except Exception as exc:  # noqa: BLE001 - a plan that cannot be read never races
        plan = {"action": "skip", "reason": f"plan failed: {type(exc).__name__}: {exc}"}
    action = plan.get("action")
    with _COND:
        if _JOB[0] is not job:
            return dict(_STATUS)
        if action == "skip":
            job.done = True
            _set_status("skipped", plan.get("reason"), done_at = time.time())
            _log(job, "skipped: %s", plan.get("reason"))
            return dict(_STATUS)
        if action == "measured":
            job.done = True
            _set_status(
                "measured",
                plan.get("reason"),
                sizes = list(plan.get("sizes") or ()),
                shape = plan.get("shape"),
                done_at = time.time(),
            )
            return dict(_STATUS)
        done = _DONE.get(plan.get("key")) if action == "run" else None
        if done is not None:
            job.done = True
            _set_status(
                done[0], done[1], sizes = list(done[2]), shape = plan.get("shape"), done_at = time.time()
            )
            return dict(_STATUS)
        if action != "run":
            job.retry_at = _clock() + idle_seconds()
            _set_status("pending", plan.get("reason") or "waiting")
            return dict(_STATUS)
        card = tuple(plan.get("key") or ())[:2] or None
        until = _COOLDOWN.get(card)
        if until is not None and _clock() < until:
            job.done = True
            _set_status(
                "skipped",
                "not measured: the race did not fit this card's time budget earlier",
                done_at = time.time(),
            )
            return dict(_STATUS)
        fits, _, reason = budget(plan, plan.get("sizes") or ())
        if reason is not None:
            return _not_measured(job, plan, reason)
        job.leftover = tuple(k for k in plan.get("sizes") or () if k not in fits)
        plan = dict(plan, sizes = fits)
        _PREEMPT.clear()
        started = job.decided_at if job.decided_at is not None else _clock()
        _STATE["running"] = True
        _STATUS["runs"] += 1
        _STATUS["started_at"] = time.time()
        _set_status("running", None, shape = plan.get("shape"))

    def abort() -> bool:
        # A request since the race started (one that landed before ``running`` set no preempt) or one in flight now.
        last = _STATE["last_activity"]
        if _PREEMPT.is_set() or (last is not None and last > started) or _work_in_flight() > 0:
            return True
        return _over_budget(job, plan, _clock() - started)

    token = _RACING.set(True)
    report: Optional[dict] = None
    failure: Optional[BaseException] = None
    try:
        report = backend.idle_batch_race(plan, abort = abort)
    except BaseException as exc:  # noqa: BLE001 - a failed race never fails Studio
        failure = exc
    finally:
        _RACING.reset(token)
        with _COND:
            _STATE["running"] = False
            job.spent += max(0.0, _clock() - started)
            last = _STATE["last_activity"]
            was_preempted = (
                _PREEMPT.is_set() or (last is not None and last > started) or _work_in_flight() > 0
            )
            _PREEMPT.clear()
            _RENDERS.clear()
            _STATE["release_owed"] = True
            _COND.notify_all()
    if not was_preempted:
        _release(job)
    if not was_preempted and (job.budget is not None or job.replan):
        with _COND:
            if _JOB[0] is not job:
                return dict(_STATUS)
            if job.budget is not None:
                return _not_measured(job, plan, job.budget)
            job.replan = False
            _set_status("pending", "re-planning the sizes that fit the time budget")
            return dict(_STATUS)
    return _finish(job, plan, report, failure, was_preempted)


def _over_budget(job: Any, plan: dict, elapsed: float) -> bool:
    """Checked before each race render: the race (this spell plus earlier ones) or a measured step outgrew the cap."""
    if job.budget is not None:
        return True
    spent = job.spent + elapsed
    if spent > max_seconds():
        job.budget = (
            f"not measured: still running after {spent / 60:.0f} min "
            f"(cap {max_seconds() / 60:g} min, {MAX_S_ENV})"
        )
        return True
    fits, _, reason = budget(plan, plan.get("sizes") or ())
    if reason is not None:
        job.budget = reason
        return True
    # The race's own first step was the first measurement: a size it no longer admits is dropped by a re-plan.
    if tuple(fits) != tuple(plan.get("sizes") or ()):
        job.replan = True
        return True
    return False


def _not_measured(job: Any, plan: dict, reason: str) -> dict:
    """Caller holds ``_COND``: the race stops for good on this load, and the card cools down."""
    card = tuple(plan.get("key") or ())[:2] or None
    if card is not None:
        _COOLDOWN[card] = _clock() + _COOLDOWN_S
    job.done = True
    _set_status("skipped", reason, done_at = time.time())
    _log(job, "%s", reason)
    return dict(_STATUS)


def _release(job: Any) -> None:
    """Hand the race's cached CUDA blocks back (no request is waiting); owed until it runs."""
    backend = job.current() if job is not None else None
    released = False
    try:
        release = getattr(backend, "idle_batch_race_release", None) if backend is not None else None
        released = bool(release()) if callable(release) else True
    except Exception:  # noqa: BLE001 - a failed release is retried at the next rest
        released = False
    with _COND:
        if released:
            _STATE["release_owed"] = False
        else:
            _STATE["release_retry_at"] = _clock() + _RELEASE_QUIET_S


def _finish(
    job: Any,
    plan: dict,
    report: Optional[dict],
    failure: Optional[BaseException],
    was_preempted: bool,
) -> dict:
    from .diffusion_batch_race import RaceRefused
    with _COND:
        if _JOB[0] is not job:
            return dict(_STATUS)
        if failure is not None and not isinstance(failure, Exception):
            raise failure
        if was_preempted or (report is not None and report.get("aborted")):
            _STATUS["aborts"] += 1
            _set_status("pending", "a request arrived; resumes in the next idle spell")
            _log(
                job,
                "a request arrived mid-race; the size under way stored nothing and resumes when idle",
            )
            return dict(_STATUS)
        if isinstance(failure, RaceRefused):
            job.retry_at = _clock() + max(idle_seconds(), _RETRY_S)
            _set_status("pending", str(failure))
            return dict(_STATUS)
        if failure is not None:
            job.done = True
            _set_status(
                "skipped", f"race failed: {type(failure).__name__}: {failure}", error = repr(failure)
            )
            _log(job, "failed: %r", failure)
            return dict(_STATUS)
        sizes = report.get("sizes") if isinstance(report, dict) else {}
        stored = sorted(
            int(k) for k, v in (sizes or {}).items() if isinstance(v, dict) and v.get("persisted")
        )
        measured = sorted({*stored, *(int(k) for k in plan.get("measured") or ())})
        refused = sorted(
            int(k)
            for k, v in (sizes or {}).items()
            if isinstance(v, dict) and (v.get("memory_refused") or v.get("failed"))
        )
        skipped = [
            v["skipped"] for v in (sizes or {}).values() if isinstance(v, dict) and v.get("skipped")
        ]
        job.done = True
        if not measured and refused and min(refused) <= 2:
            final = (
                "skipped",
                "free VRAM cannot hold batch 2 without moving the resident model",
                [],
            )
        elif not measured and not refused and skipped:
            final = ("skipped", str(skipped[0]), [])
        else:
            left = ", ".join(str(k) for k in job.leftover)
            final = (
                "measured",
                f"batch {left} not measured: over this card's time budget" if left else None,
                measured,
            )
        _set_status(final[0], final[1], sizes = list(final[2]), done_at = time.time())
        if plan.get("key") is not None:
            _DONE[plan["key"]] = final
        _log(job, "done: measured sizes %s, refused for memory %s", measured, refused)
        return dict(_STATUS)


def _log(job: Any, msg: str, *args: Any) -> None:
    if job.logger is None:
        return
    try:
        job.logger.info("diffusion.batch_idle_race: " + msg, *args)
    except Exception:  # noqa: BLE001
        pass


def _ensure_worker() -> None:
    """Caller holds ``_COND``."""
    if _STATE["thread"] is None:
        thread = threading.Thread(target = _worker, name = "unsloth-batch-idle-race", daemon = True)
        _STATE["thread"] = thread
        thread.start()


def _worker() -> None:
    try:
        while True:
            with _COND:
                while True:
                    kind, value = poll()
                    if kind == "idle":
                        return
                    if kind in ("run", "release"):
                        job = value
                        break
                    _COND.wait(value)
            if kind == "release":
                _release(job)
                continue
            run_once(job)
    finally:
        with _COND:
            _STATE["thread"] = None
            if _JOB[0] is not None and not _JOB[0].done and _AUTOSTART[0]:
                _ensure_worker()


def _reset_for_tests() -> None:
    with _COND:
        _JOB[0] = None
        _STATE.update(
            active = 0,
            last_activity = None,
            running = False,
            step = None,
            canvases = set(),
            release_owed = False,
            release_retry_at = 0.0,
        )
        _PREEMPT.clear()
        _RENDERS.clear()
        _DONE.clear()
        _COOLDOWN.clear()
        _STATUS.update(
            state = "none",
            reason = None,
            sizes = [],
            shape = None,
            aborts = 0,
            runs = 0,
            started_at = None,
            done_at = None,
            error = None,
        )


def _register() -> None:
    try:
        from .diffusion_gc_settle import add_work_listener
        add_work_listener(work_changed)
    except Exception:  # noqa: BLE001 - without it, slot entries still preempt
        pass


_register()
