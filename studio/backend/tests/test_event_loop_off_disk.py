# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A saturated disk must not freeze the server.

On a Colab L4, a model download saturated the disk and every route, /api/health included, stalled for
20-30 s: the event loop thread sat in write() on the session log, and every authenticated poll did a
chmod (a journaled metadata write) plus a journal_mode probe on auth.db. These pin the fixes: the session
log is written by its own thread, nothing is lost or reordered on shutdown, a full queue drops instead of
blocking, and per-connection SQLite setup only touches the disk when something actually needs fixing.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import run as run_mod  # noqa: E402


class _SlowFile:
    """Wraps the session log file; write() sleeps while `slow` is set, like a write behind a saturated disk."""

    def __init__(self, fh, delay):
        self._fh = fh
        self.delay = delay
        self.slow = threading.Event()
        self.writer_threads = set()

    def write(self, data):
        self.writer_threads.add(threading.current_thread().name)
        if self.slow.is_set():
            time.sleep(self.delay)
        return self._fh.write(data)

    def __getattr__(self, name):
        return getattr(self._fh, name)


@pytest.fixture
def session_log(monkeypatch, tmp_path):
    """Returns arm(): installs the real session log under a temp home, with the file's write() made
    slow on demand. Armed inside the test body: pytest re-installs its own capture streams between
    fixture setup and the test call, which would displace a tee installed by the fixture."""
    import faulthandler

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.delenv("UNSLOTH_STUDIO_NO_FILE_LOG", raising = False)
    monkeypatch.delenv("UNSLOTH_STUDIO_SYNC_FILE_LOG", raising = False)
    monkeypatch.setattr(run_mod, "_session_log_writer", None, raising = False)
    was_enabled = faulthandler.is_enabled()
    wrappers = []
    saved = []

    def arm():
        saved.append((sys.stdout, sys.stderr))
        real_fdopen = os.fdopen

        def fake_fdopen(fd, *args, **kwargs):
            wrapper = _SlowFile(real_fdopen(fd, *args, **kwargs), delay = 2.0)
            wrappers.append(wrapper)
            return wrapper

        os.fdopen = fake_fdopen
        try:
            log_path = run_mod._setup_server_disk_logging()
        finally:
            os.fdopen = real_fdopen
        assert log_path is not None and len(wrappers) == 1
        assert isinstance(sys.stdout, run_mod._TeeStream)
        return Path(log_path), wrappers[0]

    try:
        yield arm
    finally:
        for wrapper in wrappers:
            wrapper.slow.clear()
        close = getattr(run_mod, "_close_session_log", None)
        if close is not None:
            close()
        if saved:
            sys.stdout, sys.stderr = saved[0]
        if not was_enabled:
            faulthandler.disable()


def test_health_answers_while_a_log_write_blocks_on_the_disk(session_log):
    """A route that logs on the event loop (as the access log does) must not wait for the disk."""
    from fastapi import FastAPI
    import httpx

    _log_path, slow_file = session_log()
    app = FastAPI()
    access = logging.getLogger("test.loop_off_disk.access")
    access.propagate = False
    access.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    access.addHandler(handler)

    @app.get("/api/health")
    async def health():
        access.info('"GET /api/health HTTP/1.1" 200')
        return {"status": "healthy"}

    async def probe():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://test") as client:
            await client.get("/api/health")  # warm up
            slow_file.slow.set()
            elapsed = []
            for _ in range(3):
                started = time.perf_counter()
                response = await client.get("/api/health")
                elapsed.append(time.perf_counter() - started)
                assert response.status_code == 200
            return elapsed

    try:
        elapsed = asyncio.run(probe())
    finally:
        access.removeHandler(handler)
    deadline = time.monotonic() + 10
    while not slow_file.writer_threads and time.monotonic() < deadline:
        time.sleep(0.01)
    assert slow_file.writer_threads, "the access line never reached the session log"
    # A request that waited on the log file takes at least one slow write (2 s); half of that
    # still tells the two apart and survives a descheduled worker under -n 4.
    assert max(elapsed) < slow_file.delay / 2, f"/api/health waited on the log file: {elapsed}"


def test_log_is_complete_and_in_order_after_shutdown_flush(session_log):
    """Interleaved writers through a slow disk: the shutdown flush lands every line, each thread in order."""
    log_path, slow_file = session_log()
    slow_file.delay = 0.002
    slow_file.slow.set()

    def emit(tag, count):
        for i in range(count):
            # One write per line: print() writes the newline separately, so threads interleave mid-line.
            sys.stdout.write(f"{tag} {i:05d}\n")

    threads = [threading.Thread(target = emit, args = (f"t{n}", 400)) for n in range(4)]
    for thread in threads:
        thread.start()
    emit("main", 400)
    for thread in threads:
        thread.join()
    sys.stderr.write("stderr-tail\n")
    run_mod._flush_standard_streams()

    lines = log_path.read_text(encoding = "utf-8").splitlines()
    for tag in ("main", "t0", "t1", "t2", "t3"):
        seen = [int(line.split()[1]) for line in lines if line.startswith(f"{tag} ")]
        assert seen == list(range(400)), f"{tag}: {len(seen)} lines, ordered={seen == sorted(seen)}"
    assert lines[-1] == "stderr-tail"


def test_session_log_writes_leave_the_calling_thread(session_log):
    _log_path, slow_file = session_log()
    print("which thread writes")
    run_mod._flush_standard_streams()
    assert threading.current_thread().name not in slow_file.writer_threads
    assert "studio-session-log" in slow_file.writer_threads


def test_normal_exit_lands_the_tail_through_a_slow_disk(tmp_path):
    """No explicit flush: interpreter exit (atexit) must still land every queued line."""
    script = textwrap.dedent(
        f"""
        import os, sys, time
        sys.path.insert(0, {_BACKEND_DIR!r})
        import run as run_mod
        real_fdopen = os.fdopen
        class Slow:
            def __init__(self, fh):
                self._fh = fh
            def write(self, data):
                time.sleep(0.005)
                return self._fh.write(data)
            def __getattr__(self, name):
                return getattr(self._fh, name)
        run_mod.os.fdopen = lambda *a, **k: Slow(real_fdopen(*a, **k))
        path = run_mod._setup_server_disk_logging()
        run_mod.os.fdopen = real_fdopen
        print("LOG", path, file=sys.__stdout__, flush=True)
        for i in range(300):
            print(f"line {{i:04d}}")
        """
    )
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = str(tmp_path), CUDA_VISIBLE_DEVICES = "")
    env.pop("UNSLOTH_STUDIO_NO_FILE_LOG", None)
    env.pop("UNSLOTH_STUDIO_SYNC_FILE_LOG", None)
    console_path = tmp_path / "console.log"
    # The console is a regular file too (`> studio.log 2>&1`), so it also goes through a writer thread.
    with open(console_path, "w") as console:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env = env,
            stdout = console,
            stderr = subprocess.STDOUT,
            timeout = 120,
            cwd = _BACKEND_DIR,
        )
    console_text = console_path.read_text(encoding = "utf-8")
    assert proc.returncode == 0, console_text[-2000:]
    log_line = next(line for line in console_text.splitlines() if line.startswith("LOG "))
    text = Path(log_line.split(" ", 1)[1]).read_text(encoding = "utf-8")
    expected = [f"line {i:04d}" for i in range(300)]
    assert [line for line in text.splitlines() if line.startswith("line ")] == expected
    assert [line for line in console_text.splitlines() if line.startswith("line ")] == expected


def test_console_on_a_regular_file_is_written_off_thread_in_order(tmp_path):
    path = tmp_path / "console.log"
    with open(path, "w", encoding = "utf-8") as out:
        err = open(os.dup(out.fileno()), "w", encoding = "utf-8")
        try:
            console_out, console_err, writers = run_mod._async_console_streams(out, err)
            assert len(writers) == 1, "stdout and stderr on one file must share one writer"
            assert isinstance(console_out, run_mod._AsyncConsole)
            for i in range(200):
                (console_out if i % 2 else console_err).write(f"c {i:03d}\n")
            for writer in writers:
                assert writer.close(timeout = 10)
        finally:
            err.close()
    got = path.read_text(encoding = "utf-8").splitlines()
    assert got == [f"c {i:03d}" for i in range(200)]


def test_console_on_a_pipe_stays_synchronous():
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as _reader, os.fdopen(write_fd, "w") as pipe_out:
        console_out, console_err, writers = run_mod._async_console_streams(pipe_out, pipe_out)
        assert writers == []
        assert console_out is pipe_out and console_err is pipe_out


@pytest.mark.parametrize("value", [b"", b"x\n", bytearray(b"x\n"), 7], ids = repr)
def test_async_console_rejects_what_a_text_file_rejects(tmp_path, value):
    """The async console stands in for a text file, so it must refuse the same writes. click.echo calls
    write(b"") to decide whether a stream is binary; a wrapper that swallowed it got encoded bytes next,
    and the writer thread died on them, taking every later console line (the API key banner) with it."""
    path = tmp_path / "console.log"
    with open(path, "w", encoding = "utf-8") as out:
        with pytest.raises(TypeError):
            out.write(value)
        console_out, _console_err, writers = run_mod._async_console_streams(out, out)
        assert isinstance(console_out, run_mod._AsyncConsole) and len(writers) == 1
        with pytest.raises(TypeError):
            console_out.write(value)
        with pytest.raises(TypeError):
            writers[0].write(value)
        console_out.write("after\n")
        assert writers[0].drain(timeout = 10)
        assert writers[0]._worker.is_alive()
        assert writers[0].close(timeout = 10)
    assert path.read_text(encoding = "utf-8") == "after\n"


def test_click_echo_on_a_console_redirected_to_a_file_reaches_the_file(tmp_path):
    """`unsloth run ... > log`: the CLI prints its banner (and the API key CI parses) with typer.echo after
    the session log is set up. Every line must reach the redirected console and the session log."""
    script = textwrap.dedent(
        f"""
        import sys
        sys.path.insert(0, {_BACKEND_DIR!r})
        import run as run_mod
        path = run_mod._setup_server_disk_logging()
        print("LOG", path, file=sys.__stderr__, flush=True)
        import click, typer
        click.echo("click line")
        typer.echo("API Key: sk-unsloth-probe")
        click.echo("err line", err=True)
        print("print line")
        print("ALIVE", all(w._worker.is_alive() for w in run_mod._async_log_writers), file=sys.__stderr__, flush=True)
        """
    )
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = str(tmp_path), CUDA_VISIBLE_DEVICES = "")
    env.pop("UNSLOTH_STUDIO_NO_FILE_LOG", None)
    env.pop("UNSLOTH_STUDIO_SYNC_FILE_LOG", None)
    console_path = tmp_path / "console.log"
    with open(console_path, "w") as console:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env = env,
            stdout = console,
            stderr = subprocess.PIPE,
            text = True,
            timeout = 120,
            cwd = _BACKEND_DIR,
        )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "ALIVE True" in proc.stderr, proc.stderr[-2000:]
    expected = ["click line", "API Key: sk-unsloth-probe", "print line"]
    console_lines = console_path.read_text(encoding = "utf-8").splitlines()
    assert [line for line in console_lines if line in expected] == expected
    log_line = next(line for line in proc.stderr.splitlines() if line.startswith("LOG "))
    log_lines = Path(log_line.split(" ", 1)[1]).read_text(encoding = "utf-8").splitlines()
    assert [line for line in log_lines if line in expected] == expected
    assert "err line" in log_lines


def test_writer_survives_a_batch_it_cannot_join():
    """Whatever ends up queued, the writer thread must keep running: once it dies, every later write is lost."""
    lines = []

    class Sink:
        def write(self, data):
            lines.append(data)

        def flush(self):
            pass

    writer = run_mod._AsyncLogFile(Sink())
    try:
        with writer._cond:
            writer._queue.append(b"not text")
            writer._cond.notify()
        writer.write("next\n")
        assert writer.drain(timeout = 10)
        assert writer._worker.is_alive()
        text = "".join(lines)
        assert text.endswith("next\n") and "dropped" in text
        assert writer.dropped >= 1
    finally:
        writer.close()


def test_full_queue_drops_with_a_counter_instead_of_blocking():
    gate = threading.Event()
    sink = []

    class Stuck:
        def write(self, data):
            gate.wait(10)
            sink.append(data)

        def flush(self):
            pass

    writer = run_mod._AsyncLogFile(Stuck(), max_queued_chars = 64)
    try:
        started = time.perf_counter()
        for i in range(200):
            writer.write(f"record {i:03d}\n")
        assert time.perf_counter() - started < 0.5
        assert writer.dropped > 0
        gate.set()
        assert writer.drain(timeout = 10)
        text = "".join(sink)
        assert "dropped while the disk was too slow" in text
        kept = [line for line in text.splitlines() if line.startswith("record ")]
        assert kept == sorted(kept)
    finally:
        gate.set()
        writer.close()


def test_writes_after_close_go_straight_to_the_file():
    lines = []

    class Sink:
        def write(self, data):
            lines.append(data)

        def flush(self):
            pass

    writer = run_mod._AsyncLogFile(Sink())
    writer.write("queued\n")
    assert writer.close(timeout = 10)
    writer.write("late\n")
    assert "".join(lines) == "queued\nlate\n"


def test_writes_after_a_timed_out_close_stay_behind_the_stuck_batch():
    lines = []
    entered, release = threading.Event(), threading.Event()

    class Stuck:
        def write(self, data):
            if data == "first\n":
                entered.set()
                release.wait(10)
            lines.append(data)

        def flush(self):
            pass

    writer = run_mod._AsyncLogFile(Stuck())
    writer.write("first\n")
    assert entered.wait(10)
    writer.write("second\n")
    assert not writer.close(timeout = 0.1)
    writer.write("late\n")
    assert lines == []
    release.set()
    deadline = time.monotonic() + 10
    while len(lines) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "".join(lines) == "first\nsecond\nlate\n"
    writer.write("direct\n")
    assert lines[-1] == "direct\n"


def test_kill_switch_keeps_the_synchronous_file(monkeypatch, tmp_path):
    import faulthandler

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_SYNC_FILE_LOG", "1")
    monkeypatch.delenv("UNSLOTH_STUDIO_NO_FILE_LOG", raising = False)
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.setattr(run_mod, "_session_log_writer", None)
    was_enabled = faulthandler.is_enabled()
    try:
        log_path = run_mod._setup_server_disk_logging()
        assert run_mod._session_log_writer is None
        assert not isinstance(sys.stdout._stream, run_mod._AsyncConsole)
        print("sync-marker")
        assert "sync-marker" in Path(log_path).read_text(encoding = "utf-8")
    finally:
        if not was_enabled:
            faulthandler.disable()


# SQLite per-connection setup


@pytest.fixture
def auth_db(tmp_path, monkeypatch):
    from auth import policy, storage
    from storage import sqlite_gate

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth" / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    monkeypatch.delenv("UNSLOTH_STUDIO_SQLITE_SETUP_EVERY_CONNECT", raising = False)
    policy.invalidate_account_cache()
    statements = []
    real_connect = sqlite_gate.connect

    def traced_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(sqlite_gate, "connect", traced_connect)
    yield storage, statements
    policy.invalidate_account_cache()


def _count_chmods(monkeypatch, path):
    calls = []
    real_chmod = os.chmod

    def counting_chmod(target, mode, *args, **kwargs):
        if Path(target) in (path, path.parent):
            calls.append((Path(target), mode))
        return real_chmod(target, mode, *args, **kwargs)

    monkeypatch.setattr(os, "chmod", counting_chmod)
    return calls


@pytest.mark.skipif(os.name == "nt", reason = "POSIX modes")
def test_auth_connection_setup_touches_the_disk_once(auth_db, monkeypatch):
    storage, statements = auth_db
    storage.get_connection().close()  # creates the DB, sets WAL
    chmods = _count_chmods(monkeypatch, storage.DB_PATH)
    statements.clear()
    for _ in range(5):
        conn = storage.get_connection()
        conn.execute("SELECT 1").fetchone()
        conn.close()
    journal = [s for s in statements if "journal_mode" in s.lower()]
    assert chmods == [], f"chmod on every connection: {chmods}"
    # One re-setup is allowed: closing the creating connection checkpoints and moves the ctime.
    assert len(journal) <= 2, f"journal_mode on every connection: {journal}"
    # synchronous is per connection and must still be set every time.
    assert sum("synchronous=normal" in s.lower() for s in statements) == 5
    assert stat.S_IMODE(storage.DB_PATH.stat().st_mode) == 0o600
    assert stat.S_IMODE(storage.DB_PATH.parent.stat().st_mode) == 0o700


@pytest.mark.skipif(os.name == "nt", reason = "POSIX modes")
def test_auth_connection_still_repairs_a_widened_mode(auth_db):
    """Security behaviour is unchanged: a widened mode is narrowed on the next connection."""
    storage, _statements = auth_db
    storage.get_connection().close()
    os.chmod(storage.DB_PATH, 0o644)
    os.chmod(storage.DB_PATH.parent, 0o755)
    storage.get_connection().close()
    assert stat.S_IMODE(storage.DB_PATH.stat().st_mode) == 0o600
    assert stat.S_IMODE(storage.DB_PATH.parent.stat().st_mode) == 0o700


def test_auth_replaced_db_file_is_set_up_again(auth_db):
    storage, _statements = auth_db
    storage.get_connection().close()
    for suffix in ("", "-wal", "-shm"):
        try:
            os.remove(str(storage.DB_PATH) + suffix)
        except FileNotFoundError:
            pass
    conn = storage.get_connection()
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
    finally:
        conn.close()
    if os.name != "nt":
        assert stat.S_IMODE(storage.DB_PATH.stat().st_mode) == 0o600


def test_auth_kill_switch_restores_per_connection_setup(auth_db, monkeypatch):
    storage, statements = auth_db
    storage.get_connection().close()
    monkeypatch.setenv("UNSLOTH_STUDIO_SQLITE_SETUP_EVERY_CONNECT", "1")
    statements.clear()
    for _ in range(3):
        storage.get_connection().close()
    assert sum(s.lower() == "pragma journal_mode=wal" for s in statements) == 3


def test_studio_db_probes_journal_mode_once(monkeypatch):
    from storage import sqlite_gate, studio_db

    statements = []
    real_connect = studio_db.connect_studio_db

    def traced(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(studio_db, "connect_studio_db", traced)
    monkeypatch.delenv("UNSLOTH_STUDIO_SQLITE_SETUP_EVERY_CONNECT", raising = False)
    studio_db.get_connection().close()
    statements.clear()
    for _ in range(5):
        conn = studio_db.get_connection()
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1
        conn.close()
    probes = [s for s in statements if s.strip().lower() == "pragma journal_mode"]
    assert len(probes) <= 1, probes


def test_sqlite_gate_still_serializes_connects():
    """The SQLite 3.51 WAL deadlock gate is untouched: opens and closes take the process-wide lock."""
    from storage import sqlite_gate

    entered = threading.Event()
    release = threading.Event()
    opened = []

    def hold():
        with sqlite_gate._CONNECTION_GATE:
            entered.set()
            release.wait(5)

    holder = threading.Thread(target = hold)
    holder.start()
    entered.wait(5)

    def open_one():
        conn = sqlite_gate.connect(":memory:")
        opened.append(time.perf_counter())
        conn.close()

    opener = threading.Thread(target = open_one)
    opener.start()
    time.sleep(0.2)
    assert opened == []
    release.set()
    opener.join(5)
    holder.join(5)
    assert len(opened) == 1
    assert isinstance(sqlite_gate.connect(":memory:"), sqlite_gate.GatedConnection)


def test_login_issues_tokens_off_the_event_loop(tmp_path, monkeypatch):
    """save_refresh_token writes auth.db; the async login route must run it in a worker thread."""
    import secrets as _secrets

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.auth as auth_routes
    from auth import authentication, policy, storage

    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "auth" / "auth.db")
    monkeypatch.setattr(storage, "_BOOTSTRAP_PW_PATH", tmp_path / ".bootstrap_password")
    monkeypatch.setattr(storage, "_bootstrap_password", None)
    policy.invalidate_account_cache()
    storage.create_initial_user(
        username = storage.DEFAULT_ADMIN_USERNAME,
        password = "human-password-123",
        jwt_secret = _secrets.token_urlsafe(64),
        must_change_password = False,
    )
    saved_on = []
    real_save = authentication.save_refresh_token

    def recording_save(*args, **kwargs):
        try:
            asyncio.get_running_loop()
            saved_on.append("event-loop")
        except RuntimeError:
            saved_on.append("worker")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(authentication, "save_refresh_token", recording_save)
    app = FastAPI()
    app.include_router(auth_routes.router, prefix = "/api/auth")
    with TestClient(app) as http:
        response = http.post(
            "/api/auth/login",
            json = {"username": storage.DEFAULT_ADMIN_USERNAME, "password": "human-password-123"},
        )
    policy.invalidate_account_cache()
    assert response.status_code == 200, response.text
    assert response.json()["refresh_token"]
    assert saved_on == ["worker"]


def _create_owner(storage):
    import secrets as _secrets
    storage.create_initial_user(
        username = storage.DEFAULT_ADMIN_USERNAME,
        password = "human-password-123",
        jwt_secret = _secrets.token_urlsafe(64),
        must_change_password = False,
    )


def test_auth_lookups_reuse_a_connection_and_see_every_write(auth_db, monkeypatch):
    """Every authenticated request reads its user row; it must not open (and, as root, fchown) a new -wal each time."""
    from storage import sqlite_gate

    storage, _statements = auth_db
    _create_owner(storage)
    opened = []
    real_connect = sqlite_gate.connect

    def counting_connect(*args, **kwargs):
        opened.append(args[0] if args else kwargs.get("database"))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(sqlite_gate, "connect", counting_connect)
    storage.close_auth_readers()
    try:
        first = storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME)
        for _ in range(10):
            assert storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME) == first
        assert len(opened) == 1, f"{len(opened)} connections for 11 lookups"
        # Not a cache: a committed change is visible to the very next lookup.
        conn = storage.get_connection()
        conn.execute(
            "UPDATE auth_user SET must_change_password = 1 WHERE username = ?",
            (storage.DEFAULT_ADMIN_USERNAME,),
        )
        conn.commit()
        conn.close()
        assert storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME)["must_change_password"] == 1
        conn = storage.get_connection()
        conn.execute("DELETE FROM auth_user WHERE username = ?", (storage.DEFAULT_ADMIN_USERNAME,))
        conn.commit()
        conn.close()
        assert storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME) is None
    finally:
        storage.close_auth_readers()


@pytest.mark.skipif(
    os.name == "nt", reason = "Windows cannot delete a SQLite file a pooled reader holds open"
)
def test_auth_reader_follows_a_replaced_database(auth_db):
    storage, _statements = auth_db
    _create_owner(storage)
    try:
        assert storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME) is not None
        for suffix in ("", "-wal", "-shm"):
            try:
                os.remove(str(storage.DB_PATH) + suffix)
            except FileNotFoundError:
                pass
        storage.get_connection().close()  # a fresh, empty auth.db at the same path
        assert storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME) is None
    finally:
        storage.close_auth_readers()


@pytest.mark.skipif(os.name == "nt", reason = "POSIX modes")
def test_auth_reader_still_narrows_a_widened_mode(auth_db):
    storage, _statements = auth_db
    _create_owner(storage)
    try:
        storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME)
        os.chmod(storage.DB_PATH, 0o644)
        os.chmod(storage.DB_PATH.parent, 0o755)
        storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME)
        assert stat.S_IMODE(storage.DB_PATH.stat().st_mode) == 0o600
        assert stat.S_IMODE(storage.DB_PATH.parent.stat().st_mode) == 0o700
    finally:
        storage.close_auth_readers()


def test_auth_reader_kill_switch_opens_per_lookup(auth_db, monkeypatch):
    from storage import sqlite_gate

    storage, _statements = auth_db
    _create_owner(storage)
    storage.close_auth_readers()
    monkeypatch.setenv("UNSLOTH_STUDIO_SQLITE_SETUP_EVERY_CONNECT", "1")
    opened = []
    real_connect = sqlite_gate.connect
    monkeypatch.setattr(
        sqlite_gate, "connect", lambda *a, **k: opened.append(1) or real_connect(*a, **k)
    )
    for _ in range(3):
        storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME)
    assert len(opened) == 3


def test_auth_reader_concurrent_lookups(auth_db):
    storage, _statements = auth_db
    _create_owner(storage)
    errors = []

    def worker():
        try:
            for _ in range(50):
                assert storage.get_user_record(storage.DEFAULT_ADMIN_USERNAME) is not None
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target = worker) for _ in range(8)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert errors == []
        assert len(storage._auth_readers) <= storage._AUTH_READERS_MAX
    finally:
        storage.close_auth_readers()
