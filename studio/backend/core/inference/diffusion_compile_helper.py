# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""PyTorch waits without a limit for its compile helper process. When that stands still, Studio ends it and compiles itself."""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import sys
import threading
import time
from concurrent.futures import Future
from typing import Any, Optional

LIMIT_ENV = "UNSLOTH_DIFFUSION_COMPILE_HELPER_LIMIT_S"
_LIMIT_S = 60.0
_LOOKS = 12
# What an idle helper's own timers may use between two looks.
_IDLE_CPU_S = 0.03
_IDLE_READ_BYTES = 1 << 16
_COVERED = "__unsloth_compile_helper__"
_GUARD = "_unsloth_helper_guard"
_NEW_GUARD = threading.Lock()


def limit_seconds() -> float:
    """0 = no limit."""
    raw = (os.environ.get(LIMIT_ENV) or "").strip()
    try:
        return max(0.0, float(raw)) if raw else _LIMIT_S
    except ValueError:
        return _LIMIT_S


def _processes(pid: int) -> list:
    import psutil
    try:
        helper = psutil.Process(pid)
        return [*helper.children(recursive = True), helper]
    except psutil.Error:
        return []


def _work(pid: int) -> Optional[dict]:
    """{process: (CPU seconds, bytes read)}; None when one waits for the disk or nothing can be read."""
    import psutil

    found: dict = {}
    for process in _processes(pid):
        try:
            if process.status() == psutil.STATUS_DISK_SLEEP:
                return None
            cpu = process.cpu_times()
            io = getattr(process, "io_counters", None)
            read = getattr(io(), "read_chars", 0) if io is not None else 0
            found[(process.pid, process.create_time())] = (cpu.user + cpu.system, read)
        except psutil.Error:
            continue
    return found or None


def _stood_still(before: Optional[dict], now: Optional[dict]) -> bool:
    if not before or not now or before.keys() != now.keys():
        return False
    return all(
        now[key][0] - before[key][0] <= _IDLE_CPU_S
        and now[key][1] - before[key][1] <= _IDLE_READ_BYTES
        for key in now
    )


@contextlib.contextmanager
def _as_a_worker() -> Any:
    """A worker drops Inductor's caches at its first job; here that would drop those of the running compile."""
    module = sys.modules.get("torch._inductor.runtime.compile_tasks")
    clear = getattr(module, "clear_caches", None)
    if clear is not None:
        module.clear_caches = lambda: None
    try:
        yield
    finally:
        if clear is not None:
            module.clear_caches = clear


class _Guard:
    def __init__(self, pool: Any) -> None:
        self.pool = pool
        self.lock = threading.Lock()
        self.run_lock = threading.Lock()
        self.jobs: dict[int, tuple] = {}
        self.watching = False
        self.ended = False  # the helper stood still: compile in this process

    def submit(self, submit: Any, job: Any) -> Future:
        outer: Future = Future()
        outer.set_running_or_notify_cancel()
        with self.lock:
            here = self.ended
            if not here:
                self.jobs[id(outer)] = (outer, job)
                if not self.watching:
                    self.watching = True
                    threading.Thread(
                        target = self._watch, name = "unsloth-compile-helper", daemon = True
                    ).start()
        if here:
            self._run(outer, job)
            return outer
        try:
            inner = submit(self.pool, job)
        except BaseException:
            # A full pipe to a helper that was ended meanwhile: the watcher has this job.
            if self._take(outer):
                raise
            return outer
        inner.add_done_callback(functools.partial(self._pass_on, outer))
        return outer

    def _take(self, outer: Future) -> bool:
        with self.lock:
            return not self.ended and self.jobs.pop(id(outer), None) is not None

    def _pass_on(self, outer: Future, inner: Future) -> None:
        if not self._take(outer):
            return
        error = inner.exception()
        if error is not None:
            outer.set_exception(error)
        else:
            outer.set_result(inner.result())

    def _run(self, outer: Future, job: Any) -> None:
        pickler = self.pool.pickler
        try:
            with self.run_lock, _as_a_worker():
                result = pickler.loads(pickler.dumps(job()))  # as a worker hands it back
        except BaseException as exc:  # noqa: BLE001 - raised where the result is read
            outer.set_exception(exc)
        else:
            outer.set_result(result)

    def _watch(self) -> None:
        quiet, before = 0, None
        while True:
            limit = limit_seconds()
            time.sleep((limit or _LIMIT_S) / _LOOKS)
            with self.lock:
                if not self.jobs or self.ended:
                    self.watching = False
                    return
            try:
                now = _work(self.pool.process.pid)
            except Exception:  # noqa: BLE001 - nothing known: wait as PyTorch does
                now = None
            # Looks, not clock time: a PC that slept, or Studio itself stopped, does not count.
            quiet = quiet + 1 if limit and _stood_still(before, now) else 0
            before = now
            if quiet >= _LOOKS:
                self._end(limit)
                return

    def _end(self, limit: float) -> None:
        import psutil

        with self.lock:
            self.ended, self.watching = True, False
            jobs, self.jobs = list(self.jobs.values()), {}
        logging.getLogger(__name__).warning(
            "diffusion.compile_helper: PyTorch's compile helper stood still for %.0f s with %d open jobs; "
            "Studio ended it and compiles by itself until the next start",
            limit,
            len(jobs),
        )
        pid = self.pool.process.pid
        with contextlib.suppress(psutil.Error):
            psutil.Process(pid).suspend()  # else it starts new workers for the ended ones
        for process in _processes(pid):
            with contextlib.suppress(psutil.Error):
                process.kill()
        for outer, job in jobs:
            self._run(outer, job)


def _guard(pool: Any) -> _Guard:
    guard = pool.__dict__.get(_GUARD)
    if guard is None:
        with _NEW_GUARD:
            guard = pool.__dict__.setdefault(_GUARD, _Guard(pool))
    return guard


def cover(module: Any) -> bool:
    """``module``: torch._inductor.compile_worker.subproc_pool."""
    pool = getattr(module, "SubprocPool", None)
    submit = getattr(pool, "submit", None)
    if submit is None or getattr(submit, _COVERED, False) or not limit_seconds():
        return False

    @functools.wraps(submit)
    def guarded(self: Any, job_fn: Any, *args: Any, **kwargs: Any) -> Future:
        if args or kwargs:
            job_fn = functools.partial(job_fn, *args, **kwargs)
        return _guard(self).submit(submit, job_fn)

    setattr(guarded, _COVERED, True)
    pool.submit = guarded
    for name in ("wakeup", "quiesce"):
        send = getattr(pool, name, None)
        if send is None:
            continue

        @functools.wraps(send)
        def open_only(self: Any, _send: Any = send) -> None:
            if not _guard(self).ended:  # a closed pool raises, and every compile calls wakeup()
                _send(self)

        setattr(pool, name, open_only)
    return True
