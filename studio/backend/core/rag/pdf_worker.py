# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runs PDF work in child processes that can be ended: MuPDF holds the interpreter lock while it reads a page."""

from __future__ import annotations

import contextlib
import contextvars
import faulthandler
import gc
import logging
import os
import pickle
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

_MAX_BYTES = 2 * 1024 * 1024 * 1024
_MAX_PAGE_SECONDS = 120
_MIN_CALL_SECONDS = 600
_CALL_SECONDS_PER_PAGE = 5
_IDLE_SECONDS = 120
_RETRY_SECONDS = 300
# Of all files together; a file that arrives while they are all taken still gets one.
_MAX_READERS = 4
# A long PDF's other readers get less: they start only while this much memory is free for each.
_MAX_SPARE_BYTES = 1024 * 1024 * 1024
_READY = "ready"

_slots = threading.BoundedSemaphore(2)
_idle: list[_Reader] = []
_idle_lock = threading.Lock()
_files = _spares = 0  # readers at work: one for each file, and the others of long files
_count_lock = threading.Lock()
_in_child = False
_unavailable_until = 0.0
_stop: contextvars.ContextVar[Callable[[], object] | None] = contextvars.ContextVar(
    "pdf_stop", default = None
)
_placed: contextvars.ContextVar[bool] = contextvars.ContextVar("pdf_placed", default = False)


class PdfStopped(ValueError):
    """``page`` is 1-based; None when unknown. Not ``timed_out``: its memory, or it crashed."""

    def __init__(
        self,
        page: int | None,
        timed_out: bool = False,
    ):
        self.page = page
        self.timed_out = timed_out
        where = f"page {page} of this file" if page else "this file"
        super().__init__(f"{where} takes too much time or memory to read")


class PdfCancelled(ValueError):
    def __init__(self):
        super().__init__("reading the PDF was stopped")


@contextlib.contextmanager
def stop_when(stopped: Callable[[], object]):
    token = _stop.set(stopped)
    try:
        yield
    finally:
        _stop.reset(token)


def here() -> bool:
    return (
        _in_child
        or time.monotonic() < _unavailable_until
        or os.environ.get("UNSLOTH_STUDIO_PDF_WORKER") == "0"
    )


def _quitting() -> bool:
    from utils.process_lifetime import is_process_shutting_down
    return is_process_shutting_down()


class _Reader:
    def __init__(self) -> None:
        from utils.process_lifetime import adopt_pid, child_popen_kwargs, spawn_on_lifetime_thread
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs

        self.process = spawn_on_lifetime_thread(
            lambda: subprocess.Popen(
                [sys.executable, "-m", "core.rag.pdf_worker"],
                cwd = Path(__file__).parents[2],
                stdin = subprocess.PIPE,
                stdout = subprocess.PIPE,
                **child_popen_kwargs(),
                **windows_hidden_subprocess_kwargs(),
            )
        )
        adopt_pid(self.process.pid)
        threading.Thread(target = self._reap, daemon = True).start()
        self.used = time.monotonic()
        try:
            if _quitting():
                raise PdfCancelled
            # Not process.pid: on Windows a virtual environment's python.exe starts the real reader.
            ready, self.pid = pickle.load(self.process.stdout)
        except Exception:
            self.close()
            raise
        if ready != _READY:
            self.close()
            raise OSError("the PDF reader did not start")

    def _reap(self) -> None:
        from utils.process_lifetime import forget_pid
        self.process.wait()
        forget_pid(self.process.pid)

    def close(self) -> None:
        self.process.kill()
        for pipe in (self.process.stdin, self.process.stdout):
            with contextlib.suppress(OSError):
                pipe.close()
        self.process.wait()

    def larger_than(self, size: int) -> bool:
        from ..inference.web_documents import _outgrown
        return _outgrown(self.pid, size)

    def _watch(
        self, done: threading.Event, stopped: Callable[[], object] | None, spare: bool
    ) -> None:
        while not done.wait(0.1):
            if stopped is not None and stopped():
                self.process.kill()
                return
            if self.larger_than(_MAX_SPARE_BYTES if spare else _MAX_BYTES):
                self.outgrown = spare
                self.process.kill()
                return

    def run(
        self,
        job: tuple,
        stopped: Callable[[], object] | None,
        spare: bool = False,
    ):
        page, reported = None, time.monotonic()
        self.outgrown = False
        done = threading.Event()
        watcher = threading.Thread(target = self._watch, args = (done, stopped, spare), daemon = True)
        watcher.start()
        try:
            pickle.dump(job, self.process.stdin)
            self.process.stdin.flush()
            while isinstance(answer := pickle.load(self.process.stdout), int):
                page, reported = answer, time.monotonic()
            return answer
        except (EOFError, OSError, pickle.UnpicklingError):
            if _quitting() or (stopped is not None and stopped()):
                raise PdfCancelled from None
            if self.outgrown:
                raise MemoryError("a spare reader needs more memory") from None
            # Its clock starts just before the report arrives here; page 0 is the whole file's limit.
            timed_out = page == 0 or time.monotonic() - reported > 0.9 * job[3]
            raise PdfStopped(page or None, timed_out) from None
        finally:
            done.set()
            watcher.join()
            self.used = time.monotonic()


def _take_reader() -> _Reader:
    with _idle_lock:
        ready = _idle[:]
        _idle.clear()
        now, kept = time.monotonic(), None
        for reader in ready:
            # A margin, so that it does not leave while it is given work.
            if reader.process.poll() is not None or now - reader.used > _IDLE_SECONDS - 20:
                reader.close()
            elif kept is None:
                kept = reader
            else:
                _idle.append(reader)
    return kept or _Reader()


@contextlib.contextmanager
def place_for_file():
    """One place for all calls inside, so that a file is counted from its first step to its last."""
    global _files
    if _placed.get():
        yield
        return
    with _slots if _stop.get() is None else contextlib.nullcontext():
        with _count_lock:
            _files += 1
        token = _placed.set(True)
        try:
            yield
        finally:
            _placed.reset(token)
            with _count_lock:
                _files -= 1


def call(
    function: Callable,
    args: tuple,
    kwargs: dict,
    seconds: float | None = None,
):
    """``function(*args, **kwargs)`` in a reader. ``seconds`` is for one page, or for a step without pages."""
    with place_for_file():
        return _call(function, args, kwargs, seconds, _stop.get())


def _call(
    function,
    args,
    kwargs,
    seconds,
    stopped,
    spare = False,
):
    global _unavailable_until
    try:
        reader = _take_reader()
    except PdfCancelled:
        raise
    except Exception:
        if spare:
            raise
        logger.warning("PDFs are read in the main process: no reader starts", exc_info = True)
        _unavailable_until = time.monotonic() + _RETRY_SECONDS
        return function(*args, **kwargs)
    kept = False
    try:
        job = (function, args, kwargs, seconds or _MAX_PAGE_SECONDS)
        ok, value = reader.run(job, stopped, spare)
        limit = _MAX_SPARE_BYTES if spare else _MAX_BYTES
        kept = reader.process.poll() is None and not reader.larger_than(limit // 4)
    finally:
        if kept:
            with _idle_lock:
                _idle.append(reader)
        else:
            reader.close()
    if ok:
        return value
    raise value


def spare_readers() -> int:
    """How many readers may start beside the one of a file that is about to be read."""
    if here():
        return 0
    try:
        from utils.cpu_threads import _cpu_quota_cpus, _usable_cpus
        from utils.host_memory import usable_host_ram_mib

        cpus = min(_usable_cpus(), _cpu_quota_cpus() or sys.maxsize)
        free = (usable_host_ram_mib() or 0) * 1024 * 1024
    except Exception:  # noqa: BLE001 - unknown means none to spare
        return 0
    readers, files = min(_MAX_READERS, cpus // 2), _files + (not _placed.get())
    return max(
        0,
        min(
            readers // files - 1,
            readers - files - _spares,
            # Room for each to reach its limit: a computer short of memory keeps reading with one.
            (free - files * _MAX_BYTES) // _MAX_SPARE_BYTES - _spares,
        ),
    )


@contextlib.contextmanager
def spare_places(most: int):
    """How many of ``most`` further readers may start; their places are taken until the end."""
    global _spares
    with _count_lock:  # asked and taken in one step: two files may arrive together
        taken = max(0, min(most, spare_readers()))
        _spares += taken
    try:
        yield taken
    finally:
        with _count_lock:
            _spares -= taken


def call_together(function: Callable, jobs: list[tuple]) -> list | None:
    """``function(*args)`` for each job at the same time; the first one waits for a place as in call(),
    the others have theirs from spare_places().

    None when it has to be done as one job: a job failed, but not by its time limit."""
    stopped = _stop.get()
    answers: list = [None] * len(jobs)
    errors: list[BaseException] = []
    failed = threading.Event()

    def ended() -> bool:
        return failed.is_set() or bool(stopped is not None and stopped())

    def do(number: int) -> None:
        try:
            with contextlib.nullcontext() if number else place_for_file():
                answers[number] = _call(function, jobs[number], {}, None, ended, spare = number > 0)
        except BaseException as exc:  # noqa: BLE001 - raised below
            errors.append(exc)
            if not (isinstance(exc, PdfStopped) and exc.timed_out):
                failed.set()

    threads = []
    try:
        for number in range(1, len(jobs)):
            thread = threading.Thread(target = do, args = (number,), daemon = True)
            thread.start()
            threads.append(thread)
    except RuntimeError as exc:  # the system has no thread left
        errors.append(exc)
        failed.set()
    do(0)
    for thread in threads:
        thread.join()
    if not errors:
        return answers
    for error in errors:
        if not isinstance(error, Exception):
            raise error
    if (stopped is not None and stopped()) or _quitting():
        raise PdfCancelled
    if failed.is_set():
        logger.info("a long PDF is read again by one reader: %s", errors[0])
        return None
    # One reader would have met this page first.
    raise min(errors, key = lambda error: error.page or sys.maxsize)


def _serve() -> None:
    global _in_child
    _in_child = True
    # Ctrl+C reaches the whole terminal; Studio ends its readers itself.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.environ.setdefault("PYMUPDF_SUGGEST_LAYOUT_ANALYZER", "0")
    logging.basicConfig(format = "%(levelname)s: %(message)s")
    jobs, answers = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    nowhere = open(os.devnull, "wb")
    # MuPDF prints there.
    os.dup2(2, 1)
    page_seconds = finish = 0.0

    def limit(seconds: float) -> None:
        # Its thread ends the process even while MuPDF holds the interpreter.
        faulthandler.dump_traceback_later(seconds, exit = True, file = nowhere)

    def send(answer: bytes) -> None:
        answers.write(answer)
        answers.flush()

    limit(_IDLE_SECONDS)
    gc.disable()  # a tenth of the import's time
    with contextlib.suppress(ImportError):  # reported by the first call, as without a reader
        import pymupdf

        load_page = pymupdf.Document.load_page

        def load_and_report(self, page_id):
            nonlocal finish
            if not finish:
                finish = time.monotonic() + max(
                    _MIN_CALL_SECONDS, _CALL_SECONDS_PER_PAGE * self.page_count
                )
            limit(page_seconds)
            if time.monotonic() > finish:
                send(pickle.dumps(0))  # the whole file, not this page
                os._exit(1)
            if isinstance(page_id, int):
                send(pickle.dumps(page_id % max(self.page_count, 1) + 1))
            return load_page(self, page_id)

        pymupdf.Document.load_page = load_and_report
    gc.enable()
    send(pickle.dumps((_READY, os.getpid())))
    while True:
        limit(_IDLE_SECONDS)
        try:
            function, args, kwargs, page_seconds = pickle.load(jobs)
        except EOFError:
            return
        finish = 0.0
        limit(page_seconds)
        try:
            answer = pickle.dumps((True, function(*args, **kwargs)))
        except Exception as exc:  # noqa: BLE001 - raised again by call()
            try:
                answer = pickle.dumps((False, exc))
                pickle.loads(answer)
            except Exception:  # noqa: BLE001 - MuPDF's own errors do not travel
                answer = pickle.dumps((False, RuntimeError(str(exc))))
        send(answer)
        del function, args, kwargs, answer


if __name__ == "__main__":
    from core.rag import pdf_worker
    pdf_worker._serve()
