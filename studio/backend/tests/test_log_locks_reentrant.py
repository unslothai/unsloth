# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A finalizer that logs, collected while its thread holds a lock on the logging path, must not hang Studio.

Each case forces the collection inside the lock, in a subprocess: with a plain Lock the thread waits for itself."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

_PRELUDE = """
import collections, faulthandler, gc, io, os, sys, threading
import loggers.config as config
import structlog

config.LogConfig.setup_logging(env = "production", quiet_progress_bars = False)
log = structlog.get_logger("test")


class Garbage:
    def __init__(self, act):
        self.me, self.act = self, act

    def __del__(self):
        self.act()


def collect_once():
    if gc.garbage_pending:
        gc.garbage_pending = False
        gc.collect()


def leave(act):
    Garbage(act)
    gc.garbage_pending = True


gc.garbage_pending = False
gc.disable()


def run(work):
    worker = threading.Thread(target = work, daemon = True)
    worker.start()
    worker.join(20)
    if worker.is_alive():
        os.write(2, b"HUNG")
        faulthandler.dump_traceback()
        os._exit(3)
"""

_STDOUT = """
class Stream(io.StringIO):
    def write(self, text):
        written = super().write(text)
        collect_once()
        return written


real, sys.stdout = sys.stdout, Stream()
leave(lambda: log.info("finalizer"))
run(lambda: (log.info("first"), log.info("second")))
real.write(sys.stdout.getvalue())
real.flush()
"""

_REDACTION = """
from utils import native_path_leases as leases


class Paths(list):
    def __iter__(self):
        collect_once()
        return super().__iter__()


leases._NATIVE_PATH_REDACTIONS = Paths(["/secret/model.gguf"])
leave(lambda: log.info("finalizer"))
run(lambda: (log.info("first /secret/model.gguf"), log.info("second")))
"""

# The session log: a write from inside append() (the caller's side) or from inside the writer thread's join.
_FILE = """
import run as studio_run


class Queue(collections.deque):
    def append(self, item):
        super().append(item)
        if WHERE == "caller":
            collect_once()

    def __iter__(self):
        if WHERE == "writer":
            collect_once()
        return super().__iter__()


out = io.StringIO()
writer = studio_run._AsyncLogFile(out)
with writer._cond:
    writer._queue = Queue()
leave(lambda: writer.write('{"event": "finalizer"}\\n'))


def work():
    writer.write('{"event": "first"}\\n')
    assert writer.drain(8)
    writer.write('{"event": "second"}\\n')
    assert writer.drain(8)


run(work)
sys.stdout.write(out.getvalue())
sys.stdout.flush()
"""

# The collection falls between the writer finding its queue empty and waiting: nobody hears that write's notify.
_WAIT = """
import run as studio_run

out = io.StringIO()
writer = studio_run._AsyncLogFile(out)
wait = writer._cond.wait
reached = threading.Event()


def collecting_wait(timeout = None):
    if threading.current_thread() is writer._worker and gc.garbage_pending:
        collect_once()
        reached.set()
    return wait(timeout)


writer._cond.wait = collecting_wait
leave(lambda: writer.write('{"event": "finalizer"}\\n'))


def work():
    writer.write('{"event": "first"}\\n')
    assert reached.wait(8)
    assert writer.drain(8), "the write was never picked up"
    writer.write('{"event": "second"}\\n')
    assert writer.drain(8)
    os.write(1, out.getvalue().encode())
    os._exit(0)


run(work)
"""

# The writer thread collects under its own lock while another thread prints and waits for that lock.
_CROSSED = """
import time
import run as studio_run


def printing():
    if config._STDOUT_LOCK.acquire(blocking = False):
        config._STDOUT_LOCK.release()
        return False
    return True


class Queue(collections.deque):
    def __iter__(self):
        if gc.garbage_pending:
            threading.Thread(target = log.info, args = ("second",), daemon = True).start()
            while not printing():
                time.sleep(0.01)
            time.sleep(0.1)
            collect_once()
        return super().__iter__()


out, real = io.StringIO(), sys.stdout
writer = studio_run._AsyncLogFile(out)
with writer._cond:
    writer._queue = Queue()
sys.stdout = studio_run._TeeStream(None, writer)
leave(lambda: log.info("finalizer"))


def work():
    log.info("first")
    while out.getvalue().count("\\n") < 3:
        time.sleep(0.01)


run(work)
real.write(out.getvalue())
real.flush()
"""

# The last batch after a close() that timed out on a stuck disk.
_CLOSED = """
import run as studio_run

entered, disk = threading.Event(), threading.Event()


class Stuck(io.StringIO):
    def write(self, text):
        entered.set()
        disk.wait()
        return super().write(text)


class Queue(collections.deque):
    def __iter__(self):
        collect_once()
        return super().__iter__()


out = Stuck()
writer = studio_run._AsyncLogFile(out)
writer.write('{"event": "first"}\\n')
assert entered.wait(8)
with writer._cond:
    writer._queue = Queue()
leave(lambda: writer.write('{"event": "finalizer"}\\n'))
writer.write('{"event": "second"}\\n')
assert not writer.close(0.1)
disk.set()
run(lambda: writer._worker.join())
sys.stdout.write(out.getvalue())
sys.stdout.flush()
"""

_GATED_CLIENT = """
from core.inference.inference_gate import gated_async_client
from core.rag import conversation_archive as archive


class Notes(dict):
    def update(self, *items):
        collect_once()
        super().update(*items)


archive._noted_branches = Notes()
client = gated_async_client()
client.me = client
del client
gc.garbage_pending = True
run(lambda: archive._requeue([]))
assert archive._inference_depth == 0
log.info("first")
log.info("finalizer")
log.info("second")
"""

# The collected client starts the idle worker, which takes every noted chat while note_branch walks them.
_NOTED = """
from core.inference.inference_gate import gated_async_client
from core.rag import conversation_archive as archive

archive.enabled = lambda: True
archive._prewarm_jobs = lambda jobs: None
client = gated_async_client()
client.me = client
del client


def stopped():
    gc.collect()
    return True


archive._noted_branches[("", "old")] = (None, "old", [], stopped)
run(lambda: archive.note_branch("new", [{"role": "user", "content": "x"}]))
assert [key[1] for key in archive._noted_branches] == ["new"]
"""


def _events(script):
    done = subprocess.run(
        [sys.executable, "-c", _PRELUDE + script],
        cwd = Path(__file__).resolve().parents[1],
        capture_output = True,
        text = True,
        timeout = 120,
    )
    assert "HUNG" not in done.stderr, (
        "threads wait for each other or for themselves:\n" + done.stderr[-3000:]
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return [json.loads(line)["event"] for line in done.stdout.splitlines()]


@pytest.mark.parametrize(
    "script",
    [
        _STDOUT,
        _REDACTION,
        'WHERE = "caller"\n' + _FILE,
        'WHERE = "writer"\n' + _FILE,
        _WAIT,
        _CROSSED,
        _CLOSED,
        _GATED_CLIENT,
    ],
    ids = [
        "stdout",
        "redaction",
        "file_caller",
        "file_writer",
        "wait",
        "crossed",
        "closed",
        "gated_client",
    ],
)
def test_a_finalizer_that_logs_inside_the_lock_does_not_hang(script):
    events = [event.replace(" <native_path>", "") for event in _events(script)]
    assert sorted(events) == ["finalizer", "first", "second"]
    assert events.index("first") < events.index("second")
    if script in (_CROSSED, _CLOSED):
        assert events[-1] == "finalizer"


def test_noting_a_chat_survives_a_finalizer_that_takes_the_noted_ones():
    assert _events(_NOTED) == []


_THREADS = """
import run as studio_run

path = PATH
writer = studio_run._AsyncLogFile(open(path, "w", encoding = "utf-8"))
sys.stdout = studio_run._TeeStream(None, writer)
gc.enable()
gc.set_threshold(50, 2, 2)


def lines(thread):
    for number in range(500):
        log.info("line", thread = thread, number = number)
        Garbage(lambda number = number: log.info("finalizer", thread = -1, number = number))


threads = [threading.Thread(target = lines, args = (n,), daemon = True) for n in range(8)]
run(lambda: ([t.start() for t in threads], [t.join() for t in threads]))
gc.collect()
assert writer.close() and not writer.dropped
"""


def test_lines_from_many_threads_stay_whole_and_in_order(tmp_path):
    path = tmp_path / "session.log"
    _events(_THREADS.replace("PATH", repr(str(path)), 1))
    seen = {thread: [] for thread in range(-1, 8)}
    for line in path.read_text(encoding = "utf-8").splitlines():
        record = json.loads(line)
        seen[record["thread"]].append(record["number"])
    assert len(seen.pop(-1)) == 8 * 500
    assert all(numbers == list(range(500)) for numbers in seen.values())
