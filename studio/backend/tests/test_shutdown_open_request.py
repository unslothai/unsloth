# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A request that is still open when Unsloth quits must not skip the shutdown cleanup, nor be cut off by it."""

from __future__ import annotations

import ast
import asyncio
import ctypes
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn

import run


class _App:
    """Answers /slow after `slow` seconds and records when the lifespan's cleanup ran."""

    def __init__(self, slow):
        self.slow, self.events = slow, []
        self.in_request = threading.Event()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await receive()
            await send({"type": "lifespan.startup.complete"})
            await receive()
            await asyncio.to_thread(self.events.append, "cleanup")
            await send({"type": "lifespan.shutdown.complete"})
            return
        self.in_request.set()
        await asyncio.sleep(self.slow)
        self.events.append("answered")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"done"})


class _Server(uvicorn.Server):
    open_request_grace = 0.3

    def __init__(self, config):
        super().__init__(config)
        self.cleanup_done = threading.Event()

    async def shutdown(self, *args, **kwargs):
        cleanup = run._clean_up_past_open_requests(self)
        try:
            await super().shutdown(*args, **kwargs)
        finally:
            cleanup.cancel()


@pytest.fixture
def serve(monkeypatch):
    clients = []

    def start(app, request = True):
        server = _Server(uvicorn.Config(app, host = "127.0.0.1", port = 0, log_level = "error"))
        thread = threading.Thread(target = server.run, daemon = True)
        thread.start()
        deadline = time.monotonic() + 20
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        client = socket.create_connection(server.servers[0].sockets[0].getsockname())
        clients.append(client)
        if request:
            client.sendall(b"GET /slow HTTP/1.1\r\nHost: x\r\n\r\n")
            assert app.in_request.wait(10)
        monkeypatch.setattr(run, "_server", server)
        monkeypatch.setattr(run, "_server_thread", thread)
        return server, thread, client

    yield start
    for client in clients:
        client.close()


def test_the_cleanup_runs_although_a_request_never_ends(serve):
    app = _App(slow = 60)
    server, thread, _client = serve(app)
    server.should_exit = True
    started = time.monotonic()
    run._wait_for_server_shutdown(timeout = 0.05)
    assert app.events == ["cleanup"]
    assert 0.2 < time.monotonic() - started < 10
    assert thread.is_alive()  # not cut off: the process exit ends it, as before


def test_a_request_that_outlasts_the_grace_still_gets_its_answer(serve):
    app = _App(slow = 1.0)
    server, thread, client = serve(app)
    server.should_exit = True
    client.settimeout(20)
    assert client.recv(4096).startswith(b"HTTP/1.1 200")
    thread.join(20)
    assert not thread.is_alive()
    assert app.events == ["cleanup", "answered"]  # once, though uvicorn asks again at its end


def test_a_request_within_the_grace_is_answered_before_the_cleanup(serve):
    app = _App(slow = 0.05)
    server, thread, client = serve(app)
    server.open_request_grace = 30
    server.should_exit = True
    client.settimeout(20)
    assert client.recv(4096).startswith(b"HTTP/1.1 200")
    thread.join(20)
    assert app.events == ["answered", "cleanup"]


def test_without_an_open_request_nobody_waits_for_the_grace(serve):
    app = _App(slow = 0)
    server, thread, _client = serve(app, request = False)
    server.open_request_grace = 30
    server.should_exit = True
    started = time.monotonic()
    run._wait_for_server_shutdown()
    assert app.events == ["cleanup"] and not thread.is_alive()
    assert time.monotonic() - started < 5


@pytest.mark.parametrize("after_ctrl_c", [False, True])
def test_a_closed_console_window_waits_for_the_cleanup(serve, monkeypatch, after_ctrl_c):
    app = _App(slow = 60)
    server, _thread, _client = serve(app)
    monkeypatch.setattr(run, "_shutdown_event", threading.Event())
    monkeypatch.setattr(run, "_graceful_shutdown", lambda s: setattr(s, "should_exit", True))
    monkeypatch.setattr(run, "_OPEN_REQUEST_GRACE_SHORT", 0.2)
    server.open_request_grace = 60
    if after_ctrl_c:
        server.should_exit = True
        time.sleep(0.5)  # the server is already waiting out the long grace
    run._run_console_shutdown(run._console_shutdown)
    assert run._shutdown_event.is_set()  # ends the waiting loops
    assert app.events == ["cleanup"]  # Windows ends the process as soon as this returns


def test_every_way_to_start_the_server_gets_the_console_handler():
    """`unsloth studio` never reaches run.py's __main__, so run_server itself has to install it."""
    tree = ast.parse(Path(run.__file__).read_text(encoding = "utf-8"))
    callers = [
        getattr(top, "name", "module level")
        for top in tree.body
        for call in ast.walk(top)
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", "") == "_install_windows_console_handler"
    ]
    assert callers == ["run_server"]


# Serves with this file's _App and one open request, writes the pid, then waits as `unsloth studio` does.
_CONSOLE_CHILD = """
import os, sys, threading
from pathlib import Path
sys.path[:0] = sys.argv[1:3]
import test_shutdown_open_request as t
app = t._App(slow = 60)
app.events = type("Marks", (list,), {"append": lambda self, x: Path(sys.argv[3], x).touch()})()
server = t._Server(t.uvicorn.Config(app, host = "127.0.0.1", port = 0, log_level = "error"))
thread = threading.Thread(target = server.run, daemon = True)
thread.start()
while not server.started:
    pass
client = t.socket.create_connection(server.servers[0].sockets[0].getsockname())
client.sendall(b"GET /slow HTTP/1.1\\r\\nHost: x\\r\\n\\r\\n")
app.in_request.wait(10)
t.run._server, t.run._server_thread, t.run._shutdown_event = server, thread, threading.Event()
t.run._graceful_shutdown = lambda server: setattr(server, "should_exit", True)
installed = [t.run._install_windows_console_handler(t.run._console_shutdown) for _ in range(2)]
import ctypes
ctypes.windll.kernel32.GetConsoleWindow.restype = ctypes.c_void_p
Path(sys.argv[3], "ready.tmp").write_text(f"{ctypes.windll.kernel32.GetConsoleWindow()} {installed}")
os.replace(Path(sys.argv[3], "ready.tmp"), Path(sys.argv[3], "ready"))
while not t.run._shutdown_event.wait(1):
    pass
t.run._wait_for_server_shutdown()
"""


@pytest.mark.skipif(sys.platform != "win32", reason = "a Windows console is Windows only")
def test_closing_a_real_console_window_runs_the_cleanup(tmp_path):
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0  # SW_HIDE
    here = Path(__file__).resolve().parent
    child = subprocess.Popen(
        [sys.executable, "-c", _CONSOLE_CHILD, str(here), str(here.parent), str(tmp_path)],
        creationflags = subprocess.CREATE_NEW_CONSOLE,
        startupinfo = startupinfo,
    )
    try:
        ready, deadline = tmp_path / "ready", time.monotonic() + 120
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        window, installed = ready.read_text().split(" ", 1)
        assert installed == "[True, True]"
        ctypes.windll.user32.PostMessageW(ctypes.c_void_p(int(window)), 0x10, 0, 0)  # WM_CLOSE
        child.wait(20)
        assert (tmp_path / "cleanup").exists()
    finally:
        child.kill()


def test_a_cleanup_that_hangs_does_not_hold_the_exit_for_good(monkeypatch, caplog):
    forever = threading.Event()
    thread = threading.Thread(target = forever.wait, daemon = True)
    thread.start()
    monkeypatch.setattr(run, "_server", SimpleNamespace(cleanup_done = threading.Event()))
    monkeypatch.setattr(run, "_server_thread", thread)
    monkeypatch.setattr(run, "_CLEANUP_TIMEOUT", 0.05)
    started = time.monotonic()
    run._wait_for_server_shutdown(timeout = 0.05)
    assert time.monotonic() - started < 5
    forever.set()


def test_the_desktop_app_gets_the_cleanup_before_it_kills_the_server():
    # stop_spawned_backend in studio/src-tauri/src/process.rs: 50 polls, 100 ms apart, then a kill.
    assert run._OPEN_REQUEST_GRACE_SHORT < 5 <= run._OPEN_REQUEST_GRACE
