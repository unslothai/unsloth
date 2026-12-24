# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Batch shapes of a resident, compiled LTX-2.5 load: compiled in idle time, never on a user's request.

A solo render records its DiT calls; an idle-only thread replays them at each size in ``SIZES`` while Studio is idle,
paused by renders and closed on unload. Until a (shape, size) pair is ready, Auto renders that shape one clip at a time."""

from __future__ import annotations

import contextlib
import os
import threading
import time
from typing import Any, Optional

ENV = "UNSLOTH_VIDEO_BATCH_RESIDENT_COMPILE"
IDLE_ENV = "UNSLOTH_VIDEO_BATCH_COMPILE_IDLE_S"
_IDLE_S = 5.0
_IDLE_MAX_S = 600.0
# Sizes that passed the paired quality gate: 4 (LPIPS gap 0.0070); 2 failed the 0.01 bar (0.0106).
SIZES = (4,)
# Caps keep the graphs under LTX2_RECOMPILE_LIMIT (64) with the solo shapes: 2 graphs per call shape per size.
_MAX_CALLS = 4
_MAX_SHAPES = 2
_MAX_RETRIES = 3
# The stance a ready batch runs under: its graphs replay, a guard miss runs eager (never compiles).
READY_STANCE = "eager_on_recompile"
ATTR = "_unsloth_video_batch_compile"
_OFF = frozenset({"0", "off", "false", "no", "disable", "disabled"})


def enabled() -> bool:
    return (os.environ.get(ENV) or "").strip().lower() not in _OFF


def idle_seconds() -> float:
    try:
        value = float((os.environ.get(IDLE_ENV) or "").strip() or _IDLE_S)
    except ValueError:
        value = _IDLE_S
    return max(0.0, min(_IDLE_MAX_S, value))


def _denoiser(state: Any) -> Any:
    return getattr(getattr(state, "pipe", None), "transformer", None)


def shapes(state: Any, create: bool = False) -> Optional["BatchShapes"]:
    pipe = getattr(state, "pipe", None)
    found = getattr(pipe, ATTR, None)
    if found is not None or not create:
        return found
    module = _denoiser(state)
    if module is None:
        return None
    found = BatchShapes(module)
    try:
        setattr(pipe, ATTR, found)
    except Exception:  # noqa: BLE001
        return None
    return found


def _candidate(state: Any) -> bool:
    from . import video_batch
    return video_batch.resident_compiled(state)


def _sizes() -> tuple:
    """The ``SIZES`` a batch may run at under the row cap (``video_batch.max_rows``); empty means no idle compile."""
    try:
        from .video_batch import max_rows
        cap = int(max_rows())
    except Exception:  # noqa: BLE001 -- no cap readable: every size
        return tuple(SIZES)
    return tuple(size for size in SIZES if int(size) <= cap)


def ready_sizes(state: Any, key: Any) -> frozenset:
    found = shapes(state)
    if found is None or key is None:
        return frozenset()
    return found.ready_sizes(key)


def shape_decline(state: Any, key: Any) -> Optional[str]:
    """Why a resident compiled load renders this shape one clip at a time, else None."""
    if key is None or not _candidate(state):
        return None
    if ready_sizes(state, key):
        return None
    return "this batch shape is not compiled yet (it compiles in idle time after a render at this shape)"


def batch_limit(state: Any, key: Any, limit: int) -> int:
    if key is None or not _candidate(state):
        return limit
    sizes = ready_sizes(state, key)
    return min(int(limit), max(sizes)) if sizes else 1


def size_decline(state: Any, key: Any, rows: int) -> Optional[str]:
    if int(rows) <= 1 or key is None or not _candidate(state):
        return None
    sizes = ready_sizes(state, key)
    if int(rows) in sizes:
        return None
    return f"a resident compiled load batches only the sizes compiled in idle time ({sorted(sizes)}), not {int(rows)}"


def batch_ready(state: Any, key: Any, rows: int) -> bool:
    return int(rows) > 1 and _candidate(state) and int(rows) in ready_sizes(state, key)


def recording(
    state: Any,
    key: Any,
    logger: Any = None,
):
    # A row cap below every compiled size never batches: recording would only feed a wasted idle compile.
    if key is None or not _sizes() or not _candidate(state):
        return contextlib.nullcontext()
    found = shapes(state, create = True)
    if found is None:
        return contextlib.nullcontext()
    return found.recording(key, logger)


def hold(state: Any, logger: Any = None) -> Optional[tuple]:
    """A render starts: stop this load's idle compile at once. Pass the result to ``release``."""
    found = shapes(state)
    if found is None:
        return None
    return found.hold(logger)


def release(
    state: Any,
    held: Optional[tuple],
    logger: Any = None,
) -> None:
    found = shapes(state)
    if held is not None:
        job, paused = held
        if paused:
            try:
                job.resume()
            except Exception:  # noqa: BLE001
                pass
    if found is not None and enabled():
        # Runs in the render's finally: a failed schedule must not fail a finished render.
        try:
            found.schedule(logger)
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.warning("video.batch_compile: the idle compile did not start (%s)", exc)


def close(state: Any) -> None:
    """Unload: stop the idle compile (it holds the denoiser) and forget every shape."""
    found = shapes(state)
    if found is not None:
        found.close()


def describe(state: Any) -> Optional[dict]:
    found = shapes(state)
    return None if found is None else found.describe()


def _batched(sample: tuple, rows: int) -> tuple:
    import torch

    spec, tensors, inference, grad, device = sample
    with torch.inference_mode(inference) if inference else torch.no_grad():
        out = [
            t.repeat((rows,) + (1,) * (t.ndim - 1)) if t.ndim > 0 and t.shape[0] == 1 else t
            for t in tensors
        ]
    return (spec, out, inference, grad, device)


class BatchShapes:
    def __init__(self, module: Any) -> None:
        self.module = module
        self._lock = threading.Lock()
        self.calls: dict = {}
        self.ready: dict = {}
        self.failed: dict = {}
        self.compile_s: dict = {}
        self.queue: list = []
        self.job: Any = None
        self.closed = False
        self.holds = 0
        self.hold_wait_s: list = []
        self.retries: dict = {}

    def ready_sizes(self, key: Any) -> frozenset:
        with self._lock:
            return frozenset(self.ready.get(key, ()))

    def _known(self, key: Any) -> bool:
        return key in self.calls or key in self.ready or key in self.failed

    def recording(
        self,
        key: Any,
        logger: Any = None,
    ):
        with self._lock:
            if self.closed or self._known(key) or len(self.calls) + len(self.ready) >= _MAX_SHAPES:
                return contextlib.nullcontext()
        return self._record(key, logger)

    @contextlib.contextmanager
    def _record(self, key: Any, logger: Any):
        from .diffusion_bg_compile import _cuda_graph_helpers

        flatten, _rebuild, graph_key = _cuda_graph_helpers()
        seen: set = set()
        samples: list = []
        failed: list = []

        def hook(module: Any, args: tuple, kwargs: dict) -> None:
            if failed or len(samples) >= _MAX_CALLS:
                return None
            try:
                import torch

                call_key = graph_key((args, kwargs))
                if call_key in seen:
                    return None
                live: list = []
                spec = flatten((args, kwargs), live)
                samples.append(
                    (
                        spec,
                        [t.detach().clone() for t in live],
                        bool(torch.is_inference_mode_enabled()),
                        bool(torch.is_grad_enabled()),
                        torch.cuda.current_device() if torch.cuda.is_available() else None,
                    )
                )
                seen.add(call_key)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{type(exc).__name__}: {exc}")
            return None

        handle = self.module.register_forward_pre_hook(hook, with_kwargs = True)
        ok = False
        try:
            yield
            ok = True
        finally:
            handle.remove()
            with self._lock:
                if failed:
                    self.failed[key] = f"record: {failed[0]}"[:300]
                elif ok and samples and not self.closed and not self._known(key):
                    self.calls[key] = samples
                    self.queue.append(key)
            if failed and logger is not None:
                logger.info("video.batch_compile: the DiT calls cannot be recorded (%s)", failed[0])

    def hold(self, logger: Any = None) -> Optional[tuple]:
        job = self.job
        if job is None or not job.compiling():
            return None
        waited, paused = job.pause(None, budget_s = 0.0, freeze = True)
        with self._lock:
            self.holds += 1
            self.hold_wait_s.append(round(float(waited), 4))
        if logger is not None:
            logger.info(
                "video.batch_compile: a render stopped the idle batch compile in %.3f s; it resumes once idle",
                waited,
            )
        return (job, paused)

    def schedule(self, logger: Any = None) -> bool:
        """Start the idle compile of the next recorded shape (one at a time). Returns whether one runs."""
        with self._lock:
            if self.closed:
                return False
            job = self.job
            if job is not None and job.compiling():
                return True
            if not self.queue:
                return False
            key = self.queue.pop(0)
            calls = self.calls.get(key)
            if not calls:
                return False
            job = _IdleCompile(self, key, calls, logger)
            self.job = job
        if not job.kick():
            with self._lock:
                self.calls.pop(key, None)
                self.failed[key] = job.error or "the idle compile did not start"
                self.job = None
            return False
        if logger is not None:
            logger.info(
                "video.batch_compile: batch sizes %s compile in idle time for %s", list(SIZES), key
            )
        return True

    def retry(self, key: Any, size: int, why: str) -> None:
        """Compile ``key`` again on its next idle job (the recorded calls are kept), up to ``_MAX_RETRIES``."""
        with self._lock:
            tries = self.retries.get(key, 0) + 1
            self.retries[key] = tries
            if self.closed:
                return
            if tries > _MAX_RETRIES:
                self.failed[key] = f"batch {size}: {why}"
                self.calls.pop(key, None)
            elif key not in self.queue:
                self.queue.append(key)

    def note(self, key: Any, size: int, seconds: Optional[float], error: Optional[str]) -> None:
        with self._lock:
            if error is None:
                self.ready.setdefault(key, set()).add(int(size))
                self.compile_s[(key, int(size))] = None if seconds is None else round(seconds, 2)
            else:
                self.failed[key] = error
            if error is not None or int(size) == (_sizes() or SIZES)[-1]:
                self.calls.pop(key, None)

    def close(self) -> None:
        with self._lock:
            self.closed = True
            job, self.job = self.job, None
            self.queue = []
            self.calls = {}
            self.ready = {}
        if job is not None:
            try:
                job.close(timeout = 60.0)
            except Exception:  # noqa: BLE001
                pass
        self.module = None

    def describe(self) -> dict:
        with self._lock:
            job = self.job
            return {
                "ready": {repr(k): sorted(v) for k, v in self.ready.items()},
                "failed": {repr(k): v for k, v in self.failed.items()},
                "compile_s": {f"{k!r}@{s}": v for (k, s), v in self.compile_s.items()},
                "queued": len(self.queue),
                "compiling": bool(job is not None and job.compiling()),
                "holds": self.holds,
                "hold_wait_s": list(self.hold_wait_s[-16:]),
                "retries": {repr(k): v for k, v in self.retries.items()},
                "job": None if job is None else job.describe(),
            }


_IDLE_COMPILE: list = []


def _IdleCompile(owner: BatchShapes, key: Any, calls: list, logger: Any) -> Any:
    """Idle compile of ``key``'s calls; built on first use, so importing this module never imports torch."""
    if not _IDLE_COMPILE:
        _IDLE_COMPILE.append(_make_idle_compile())
    return _IDLE_COMPILE[0](owner, key, calls, logger)


_WORK_POLL_S = 0.25


def _work_in_flight() -> int:
    try:
        from .diffusion_gc_settle import work_in_flight
        return int(work_in_flight())
    except Exception:  # noqa: BLE001 -- no request tracking: renders alone stop it
        return 0


def _stance_mark() -> tuple:
    """(process_stance entries so far, whether one is held now)."""
    try:
        from .diffusion_batch_race import stance_mark
        return stance_mark()
    except Exception:  # noqa: BLE001
        return (0, False)


def _busy() -> bool:
    return _work_in_flight() > 0 or bool(_stance_mark()[1])


def _make_idle_compile() -> Any:
    from .diffusion_bg_compile import BackgroundCompile
    class IdleCompile(BackgroundCompile):
        # any_compiling skips it while a render holds it: no frame starts under that render's process-wide stance.
        stopped_while_held = True

        def __init__(self, owner: BatchShapes, key: Any, calls: list, logger: Any) -> None:
            # No logger on the base: its messages speak of the load's own compile.
            super().__init__(owner.module, logger = None)
            self.owner = owner
            self.key = key
            self.calls = list(calls)
            self.sizes = _sizes()
            self.size_logger = logger
            self.idle = True
            self._settled = False
            self._idle_grace_s = idle_seconds()
            # Non-empty so kick() starts the thread; each size replaces it.
            self.samples = list(calls)

        def _boundary(self) -> None:
            # Idle means no request and no held compile stance, rechecked after every grace park.
            while True:
                super()._boundary()
                if not _busy():
                    return
                self._park_for_work()

        def _park_for_work(self) -> None:
            # Parked, so a render's pause() returns at once even without a freeze (Python 3.11, FREEZE_ENV=0).
            with self._cv:
                self._parked = True
                self._cv.notify_all()
                try:
                    while not self._closed.is_set() and _busy():
                        self._cv.wait(_WORK_POLL_S)
                finally:
                    self._parked = False

        def compiling(self) -> bool:
            # The base state reads "done" before the owner has this size's result (and between two sizes): a render
            # would miss the job and a second one could start beside it.
            thread = self._thread
            return thread is not None and thread.is_alive() and not self._settled

        def yields(self) -> bool:
            # Every compiled LTX-2.5 block calls yield_point first: a render stops it between blocks without a freeze.
            from .diffusion_bg_compile import yield_enabled
            return yield_enabled()

        def _run(self) -> None:
            try:
                self._run_sizes()
            finally:
                if self.state == "compiling":
                    self.state = "failed"
                # The owner keeps the recorded calls a retry needs; this job's input clones go with it.
                self.calls = []
                self.samples = []
                self._settled = True
                if not self._closed.is_set():
                    # The next recorded shape (or this one's retry) waits for the idle grace on its own job.
                    try:
                        self.owner.schedule(self.size_logger)
                    except Exception:  # noqa: BLE001
                        pass

        def _run_sizes(self) -> None:
            from .diffusion_bg_compile import _Closed

            try:
                from .video_ltx2 import ensure_recompile_limit

                # Per thread on torch 2.12+: the render threads raise it before each LTX-2.5 render.
                ensure_recompile_limit()
            except Exception:  # noqa: BLE001
                pass
            run = super()._run
            for size in self.sizes:
                if self._closed.is_set():
                    return
                try:
                    # Idle first: the batch inputs are 4x the recorded ones on the card.
                    self._boundary()
                except _Closed:
                    return
                try:
                    self.samples = [_batched(call, size) for call in self.calls]
                except Exception as exc:  # noqa: BLE001
                    self.owner.note(
                        self.key, size, None, f"batch {size}: {type(exc).__name__}: {exc}"
                    )
                    self._finish("failed", str(exc))
                    return
                self.state = "compiling"
                before = _stance_mark()
                run()
                if self._closed.is_set():
                    return
                after = _stance_mark()
                if self.state == "done" and (before[1] or after[1] or before[0] != after[0]):
                    # A process-wide stance (a render's eager batch) overlapped the compile: its calls may have run
                    # eager, so nothing proves this size's graphs exist.
                    self.state = "retry"
                    self.owner.retry(self.key, size, "a compile stance overlapped the idle compile")
                    return
                if self.state != "done":
                    self.owner.note(self.key, size, None, f"batch {size}: {self.error}")
                    if self.size_logger is not None:
                        self.size_logger.warning(
                            "video.batch_compile: batch %d did not compile in idle time (%s); this shape stays "
                            "one clip at a time",
                            size,
                            self.error,
                        )
                    return
                self.owner.note(self.key, size, self.compile_s, None)
                if self.size_logger is not None:
                    self.size_logger.info(
                        "video.batch_compile: batch %d compiled in idle time in %.1f s (paused %d time(s)); Auto "
                        "batches %d clips at this shape now",
                        size,
                        self.compile_s or 0.0,
                        self.pauses,
                        size,
                    )
                self.state = "compiling"
            self.state = "done"

    return IdleCompile
