# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Runs PDF work in child processes that can be ended. MuPDF keeps the interpreter lock while it reads a page, and a
small PDF can ask for hours of work or for any amount of memory: in this process that would stop all of Studio."""

from __future__ import annotations

import contextlib
import contextvars
import faulthandler
import logging
import os
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

_MAX_BYTES = 2 * 1024 * 1024 * 1024
_MAX_PAGE_SECONDS = 120
# For one call: at least this, more for a document with many pages.
_MIN_CALL_SECONDS = 600
_CALL_SECONDS_PER_PAGE = 5
# A reader starts in about a second, so it stays for the next PDF for a while.
_IDLE_SECONDS = 120
_READY = "ready"

_slots = threading.BoundedSemaphore(2)
_idle: list[_Reader] = []
_idle_lock = threading.Lock()
_in_child = False
_unavailable = False
_stop: contextvars.ContextVar[Callable[[], object] | None] = contextvars.ContextVar(
    "pdf_stop", default = None
)


class PdfStopped(ValueError):
    """The reader reached a limit; ``page`` is the 1-based page it was on, if any."""

    def __init__(self, page: int | None):
        self.page = page
        where = f"page {page} of this file" if page else "this file"
        super().__init__(f"{where} takes too much time or memory to read")

    def __reduce__(self):  # data recipes read PDFs in a process of their own
        return PdfStopped, (self.page,)


class PdfCancelled(ValueError):
    pass


@contextlib.contextmanager
def stop_when(stopped: Callable[[], object]):
    """Ends the PDF work of this thread once ``stopped()`` is true. The caller limits how much of it runs at once."""
    token = _stop.set(stopped)
    try:
        yield
    finally:
        _stop.reset(token)


def here() -> bool:
    """True where PDF work runs in this process: in a reader itself, or when readers are off or cannot start."""
    return _in_child or _unavailable or os.environ.get("UNSLOTH_STUDIO_PDF_WORKER") == "0"


class _Reader:
    def __init__(self) -> None:
        from utils.process_lifetime import child_popen_kwargs, spawn_on_lifetime_thread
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
        self.used = time.monotonic()
        try:
            # Its own number: on Windows a virtual environment's python.exe starts the real one.
            ready, self.pid = pickle.load(self.process.stdout)
        except Exception:
            self.close()
            raise
        if ready != _READY:
            self.close()
            raise OSError("the PDF reader did not start")

    def close(self) -> None:
        self.process.kill()
        for pipe in (self.process.stdin, self.process.stdout):
            with contextlib.suppress(OSError):
                pipe.close()
        self.process.wait()

    def _watch(self, done: threading.Event, stopped: Callable[[], object] | None) -> None:
        from ..inference.web_documents import _outgrown
        while not done.wait(0.1):
            if (stopped is not None and stopped()) or _outgrown(self.pid, _MAX_BYTES):
                self.process.kill()
                return

    def run(self, job: tuple, stopped: Callable[[], object] | None):
        page = None
        done = threading.Event()
        watcher = threading.Thread(target = self._watch, args = (done, stopped), daemon = True)
        watcher.start()
        try:
            pickle.dump(job, self.process.stdin)
            self.process.stdin.flush()
            while isinstance(answer := pickle.load(self.process.stdout), int):
                page = answer
            return answer
        except (EOFError, OSError, pickle.UnpicklingError):
            if stopped is not None and stopped():
                raise PdfCancelled("reading the PDF was stopped") from None
            raise PdfStopped(page or None) from None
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


def call(
    function: Callable,
    args: tuple,
    kwargs: dict,
    seconds: float | None = None,
):
    """``function(*args, **kwargs)`` in a reader. ``seconds`` is for one page, or for a step without pages."""
    global _unavailable
    stopped = _stop.get()
    slots = _slots if stopped is None else contextlib.nullcontext()
    with slots:
        try:
            reader = _take_reader()
        except Exception:
            logger.warning("PDFs are read in the main process: no reader starts", exc_info = True)
            _unavailable = True
            return function(*args, **kwargs)
        kept = False
        try:
            ok, value = reader.run((function, args, kwargs, seconds or _MAX_PAGE_SECONDS), stopped)
            kept = reader.process.poll() is None
        finally:
            if kept:
                with _idle_lock:
                    _idle.append(reader)
            else:
                reader.close()
    if ok:
        return value
    raise value


def _serve() -> None:
    global _in_child
    _in_child = True
    logging.basicConfig(format = "%(levelname)s: %(message)s")
    jobs, answers = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    nowhere = open(os.devnull, "w")
    # MuPDF prints there.
    os.dup2(2, 1)
    page_seconds = finish = 0.0

    def limit(seconds: float) -> None:
        # Its thread ends the process even while MuPDF holds the interpreter.
        faulthandler.dump_traceback_later(seconds, exit = True, file = nowhere)

    def send(answer) -> None:
        answers.write(pickle.dumps(answer))
        answers.flush()

    limit(_IDLE_SECONDS)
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
                send(0)  # the whole file, not this page
                os._exit(1)
            if isinstance(page_id, int):
                send(page_id % max(self.page_count, 1) + 1)
            return load_page(self, page_id)

        pymupdf.Document.load_page = load_and_report
    send((_READY, os.getpid()))
    while True:
        limit(_IDLE_SECONDS)
        try:
            function, args, kwargs, page_seconds = pickle.load(jobs)
        except EOFError:
            return
        finish = 0.0
        limit(page_seconds)
        try:
            answer = True, function(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - raised again by call()
            answer = False, exc
        try:
            pickle.loads(pickle.dumps(answer))
        except Exception:  # noqa: BLE001 - MuPDF's own errors do not travel
            answer = False, RuntimeError(str(answer[1]))
        send(answer)


if __name__ == "__main__":
    from core.rag import pdf_worker
    pdf_worker._serve()
