# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Batch shapes of a resident, compiled LTX-2.5 load, compiled in idle time and never on a user's request.

The DiT is compiled statically (one graph per input shape), so a batch of 2 or 4 clips is a new shape for every
compiled block. On a resident load the compiled batch is the one that wins (A100-80, 768x512x49, 8 steps, two
stages: 1.30x by 2, 1.60x by 4; RTX PRO 6000: 1.19x, 1.25x; an eager batch is about 1.0x), but its first run
compiles for 15-21 s.

So a solo render on such a load records the DiT calls of each stage it denoises (their inputs, one per call shape).
Once it ends, those calls are replayed at each size in ``SIZES`` (4 rows) on a ``diffusion_bg_compile.BackgroundCompile``
thread in idle-only mode: it waits ``UNSLOTH_VIDEO_BATCH_COMPILE_IDLE_S`` seconds after the last render and starts
no call while any other request is in flight (an image render, a chat), a render that starts stops it at its next Python call (``pause(freeze=True)``) and it resumes after that render, and an unload
closes it. A (request shape, batch size) pair is ready once every recorded call ran at that size. Until then Auto
serves that shape one clip at a time, exactly as before. A ready batch runs under the ``eager_on_recompile`` stance:
graphs the idle compile built run, and anything else runs eager instead of compiling.

``UNSLOTH_VIDEO_BATCH_RESIDENT_COMPILE=0`` turns it off (no recording, no idle compile, resident loads serial)."""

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
# The batch sizes compiled in idle time, in this order: the sizes whose paired quality gate passed on this path.
# Resident, compiled, two stages, 768x512x49, 8 steps, against the bf16 eager reference, 48 pairs per size (24 on an
# RTX PRO 6000, 24 on an A100-80): upper bound of LPIPS(batched, ref) - LPIPS(solo, ref) 0.0070 by 4 (pass), 0.0106 by 2
# (mean +0.0002, fail at the 0.01 bar), so a burst of 2 or 3 renders one clip at a time.
SIZES = (4,)
# Distinct DiT call shapes kept per request shape (two stages = 2) and request shapes compiled per load: each shape
# costs 2 graphs per size, below LTX2_RECOMPILE_LIMIT (64) with the solo shapes.
_MAX_CALLS = 4
_MAX_SHAPES = 2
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
    """This load's record of batch shapes (None before its first solo render, or when it is not a candidate)."""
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
    except Exception:  # noqa: BLE001 -- a pipe that refuses attributes: nothing is recorded
        return None
    return found


def _candidate(state: Any) -> bool:
    from . import video_batch
    return video_batch.resident_compiled(state)


def ready_sizes(state: Any, key: Any) -> frozenset:
    found = shapes(state)
    if found is None or key is None:
        return frozenset()
    return found.ready_sizes(key)


def shape_decline(state: Any, key: Any) -> Optional[str]:
    """Why Auto renders this request shape one clip at a time on a resident compiled load, else None (other loads:
    None, their reasons live in ``video_batch``)."""
    if key is None or not _candidate(state):
        return None
    if ready_sizes(state, key):
        return None
    return "this batch shape is not compiled yet (it compiles in idle time after a render at this shape)"


def batch_limit(state: Any, key: Any, limit: int) -> int:
    """At most the largest batch size compiled for ``key`` on a resident compiled load; ``limit`` elsewhere."""
    if key is None or not _candidate(state):
        return limit
    sizes = ready_sizes(state, key)
    return min(int(limit), max(sizes)) if sizes else 1


def size_decline(state: Any, key: Any, rows: int) -> Optional[str]:
    """Why a sealed batch of ``rows`` renders one clip at a time on a resident compiled load (that size was not
    compiled in idle time for ``key``), else None (other loads: None)."""
    if int(rows) <= 1 or key is None or not _candidate(state):
        return None
    sizes = ready_sizes(state, key)
    if int(rows) in sizes:
        return None
    return f"a resident compiled load batches only the sizes compiled in idle time ({sorted(sizes)}), not {int(rows)}"


def batch_ready(state: Any, key: Any, rows: int) -> bool:
    """A batch of ``rows`` at ``key`` may run the compiled graphs (resident compiled load, that size compiled)."""
    return int(rows) > 1 and _candidate(state) and int(rows) in ready_sizes(state, key)


def recording(
    state: Any,
    key: Any,
    logger: Any = None,
):
    """While active, a solo render records its DiT calls for ``key``'s idle compile (a no-op once it has them)."""
    if key is None or not _candidate(state):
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
    """The render ended: the idle compile resumes after the idle grace, and a newly recorded shape is queued."""
    found = shapes(state)
    if held is not None:
        job, paused = held
        if paused:
            try:
                job.resume()
            except Exception:  # noqa: BLE001 -- the compile resumes on close at worst
                pass
    if found is not None and enabled():
        found.schedule(logger)


def close(state: Any) -> None:
    """Unload: stop the idle compile (it holds the denoiser) and forget every shape."""
    found = shapes(state)
    if found is not None:
        found.close()


def describe(state: Any) -> Optional[dict]:
    found = shapes(state)
    return None if found is None else found.describe()


def _batched(sample: tuple, rows: int) -> tuple:
    """A recorded one-clip DiT call as ``rows`` clips: every tensor whose leading size is 1 repeated along it."""
    import torch

    spec, tensors, inference, grad, device = sample
    with torch.inference_mode(inference) if inference else torch.no_grad():
        out = [
            t.repeat((rows,) + (1,) * (t.ndim - 1)) if t.ndim > 0 and t.shape[0] == 1 else t
            for t in tensors
        ]
    return (spec, out, inference, grad, device)


class BatchShapes:
    """Per load: the recorded solo calls of each request shape, the batch sizes compiled for each, and its one idle
    compile at a time."""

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
            except Exception as exc:  # noqa: BLE001 -- an unrecordable call: this shape stays serial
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

    def note(self, key: Any, size: int, seconds: Optional[float], error: Optional[str]) -> None:
        with self._lock:
            if error is None:
                self.ready.setdefault(key, set()).add(int(size))
                self.compile_s[(key, int(size))] = None if seconds is None else round(seconds, 2)
            else:
                self.failed[key] = error
            if error is not None or int(size) == SIZES[-1]:
                # Done with this shape: drop its recorded calls.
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
            except Exception:  # noqa: BLE001 -- teardown is best effort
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
                "job": None if job is None else job.describe(),
            }


_IDLE_COMPILE: list = []


def _IdleCompile(owner: BatchShapes, key: Any, calls: list, logger: Any) -> Any:
    """An idle compile of ``key``'s calls (the class is built on first use: importing this module never imports
    torch)."""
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


def _make_idle_compile() -> Any:
    from .diffusion_bg_compile import BackgroundCompile
    class IdleCompile(BackgroundCompile):
        """The replay of one request shape's recorded DiT calls at each batch size, on a ``BackgroundCompile`` thread
        in idle-only mode (renders freeze it; unload closes it)."""

        # diffusion_bg_compile.any_compiling skips it while a render holds it: frozen or parked, it starts no frame
        # under that render's process-wide stance.
        stopped_while_held = True

        def __init__(self, owner: BatchShapes, key: Any, calls: list, logger: Any) -> None:
            # No logger on the base: its messages speak of the load's own compile.
            super().__init__(owner.module, logger = None)
            self.owner = owner
            self.key = key
            self.calls = list(calls)
            self.sizes = tuple(SIZES)
            self.size_logger = logger
            self.idle = True
            self._idle_grace_s = idle_seconds()
            # Non-empty so kick() starts the thread; each size replaces it with that size's calls.
            self.samples = list(calls)

        def _boundary(self) -> None:
            # Idle means no request at all, not only no video render: an image render or a chat request in
            # flight (diffusion_gc_settle work tracking) keeps the next call from starting.
            while not self._closed.is_set() and _work_in_flight() > 0:
                self._closed.wait(_WORK_POLL_S)
            super()._boundary()

        def _run(self) -> None:
            try:
                from .video_ltx2 import ensure_recompile_limit

                # Per thread on torch 2.12+: the render threads raise it before each LTX-2.5 render.
                ensure_recompile_limit()
            except Exception:  # noqa: BLE001 -- optimisation only
                pass
            run = super()._run
            for size in self.sizes:
                if self._closed.is_set():
                    return
                try:
                    self.samples = [_batched(call, size) for call in self.calls]
                except Exception as exc:  # noqa: BLE001 -- this shape stays serial
                    self.owner.note(
                        self.key, size, None, f"batch {size}: {type(exc).__name__}: {exc}"
                    )
                    self._finish("failed", str(exc))
                    return
                self.state = "compiling"
                run()
                if self._closed.is_set():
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
                # The next size: the counters describe one size at a time.
                self.state = "compiling"
            self.state = "done"

    return IdleCompile
