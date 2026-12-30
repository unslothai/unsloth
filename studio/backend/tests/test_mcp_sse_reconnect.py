# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A real fastmcp SSE server behind a TCP relay whose connections the test can cut."""

from __future__ import annotations

import os
import socket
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

pytest.importorskip("fastmcp")
pytest.importorskip("uvicorn")

from core.inference import mcp_client
from core.inference.mcp_client import call_tool_sync, close_mcp_sessions

SCOPE = "s=sess1:t=threadA"
SCOPE_B = "s=sess1:t=threadB"

_SERVER = """
import asyncio, socket
import uvicorn
from fastmcp import FastMCP
from fastmcp.server.middleware import Middleware

mcp = FastMCP("box")
_started = 0


def _protocol_error(code, message):
    import mcp.shared.exceptions as mcp_exceptions
    from mcp.types import ErrorData

    cls = getattr(mcp_exceptions, "MCPError", None) or mcp_exceptions.McpError
    try:
        return cls(code=code, message=message)
    except TypeError:
        return cls(ErrorData(code=code, message=message))


class ServerErrors(Middleware):
    async def on_call_tool(self, context, call_next):
        if context.message.name == "server_error":
            raise _protocol_error(-32000, context.message.arguments["message"])
        return await call_next(context)


mcp.add_middleware(ServerErrors())


@mcp.tool
def server_error(message: str) -> str:
    return "never reached"


@mcp.tool
def echo(text: str) -> str:
    return f"echo {text}"


@mcp.tool
async def slow(delay: float) -> str:
    global _started
    _started += 1
    await asyncio.sleep(delay)
    return "done"


@mcp.tool
def started() -> str:
    return f"started={_started}"


if __name__ == "__main__":
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    print(f"PORT {sock.getsockname()[1]}", flush=True)
    config = uvicorn.Config(mcp.http_app(transport="sse"), log_level="warning")
    uvicorn.Server(config).run(sockets=[sock])
"""


class _Server:
    def __init__(self, tmp_path: Path):
        script = tmp_path / "mcp_sse_server.py"
        script.write_text(textwrap.dedent(_SERVER))
        self.proc = subprocess.Popen(
            [sys.executable, str(script)],
            env = dict(os.environ, PYTHONUNBUFFERED = "1"),
            stdout = subprocess.PIPE,
            stderr = subprocess.STDOUT,
            text = True,
        )
        first = self.proc.stdout.readline()
        if not first.startswith("PORT "):
            self.proc.wait(15)
            raise RuntimeError(f"server died:\n{first}{self.proc.stdout.read()}")
        self.port = int(first.split()[1])
        self._log = []
        threading.Thread(target = self._drain, daemon = True).start()
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("server died:\n" + "".join(self._log))
            try:
                socket.create_connection(("127.0.0.1", self.port), 0.5).close()
                return
            except OSError:
                time.sleep(0.2)
        self.proc.kill()
        raise RuntimeError("server never came up")

    def _drain(self) -> None:
        # An unread pipe fills up and blocks the server.
        self._log.extend(self.proc.stdout)

    def kill(self) -> None:
        self.proc.kill()
        self.proc.wait(15)


class _Relay:
    def __init__(self, target: int):
        self.target = target
        self.accepted = 0
        self._conns: list[socket.socket] = []
        self._lock = threading.Lock()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}/sse"
        threading.Thread(target = self._accept, daemon = True).start()

    def _accept(self) -> None:
        while True:
            try:
                down, _ = self._listener.accept()
            except OSError:
                return
            try:
                up = socket.create_connection(("127.0.0.1", self.target))
            except OSError:
                down.close()
                continue
            with self._lock:
                self.accepted += 1
                self._conns += [down, up]
            for src, dst in ((down, up), (up, down)):
                threading.Thread(target = self._pump, args = (src, dst), daemon = True).start()

    @staticmethod
    def _pump(src: socket.socket, dst: socket.socket) -> None:
        try:
            while data := src.recv(65536):
                dst.sendall(data)
        except OSError:
            pass
        for sock in (src, dst):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def cut(self) -> None:
        with self._lock:
            conns, self._conns = self._conns, []
        for sock in conns:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def close(self) -> None:
        self._listener.close()
        self.cut()


@pytest.fixture(scope = "module")
def relay(tmp_path_factory):
    server = _Server(tmp_path_factory.mktemp("mcp_sse"))
    relay = _Relay(server.port)
    try:
        yield relay
    finally:
        close_mcp_sessions()
        relay.close()
        server.kill()


@pytest.fixture(autouse = True)
def clean_cache():
    yield
    close_mcp_sessions()


def _call(
    url,
    name,
    args = None,
    scope = SCOPE,
):
    return call_tool_sync(url, None, name, args or {}, timeout = 60.0, scope = scope)


def _wait_for_drop(timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(mcp_client._transport_dead(s) for s in list(mcp_client._mcp_sessions.values())):
            return
        time.sleep(0.02)


def test_a_dropped_stream_is_reconnected_for_the_next_call_in_the_chat(relay):
    assert _call(relay.url, "echo", {"text": "one"}) == "echo one"
    relay.cut()
    _wait_for_drop()
    for text in ("two", "three"):
        assert _call(relay.url, "echo", {"text": text}) == f"echo {text}"
    assert len(mcp_client._mcp_sessions) == 1


def test_a_call_cut_mid_flight_fails_once_and_is_not_rerun(relay):
    before = int(_call(relay.url, "started").split("=")[1])
    out = []
    worker = threading.Thread(
        target = lambda: out.append(_call(relay.url, "slow", {"delay": 3.0})), daemon = True
    )
    worker.start()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if _call(relay.url, "started", scope = SCOPE_B) == f"started={before + 1}":
            break
        time.sleep(0.05)
    relay.cut()
    worker.join(60)
    assert out and out[0].startswith("Error:"), out
    assert _call(relay.url, "echo", {"text": "after"}) == "echo after"
    assert _call(relay.url, "started") == f"started={before + 1}"


def test_a_restarted_server_is_reconnected_for_the_same_chat(relay, tmp_path):
    assert _call(relay.url, "echo", {"text": "one"}) == "echo one"
    first, original = _Server(tmp_path), relay.target
    relay.target = first.port
    try:
        relay.cut()
        _wait_for_drop()
        assert _call(relay.url, "echo", {"text": "two"}) == "echo two"
        first.kill()
        second = _Server(tmp_path)
        relay.target = second.port
        try:
            _wait_for_drop()
            assert _call(relay.url, "echo", {"text": "three"}) == "echo three"
            assert _call(relay.url, "echo", {"text": "four"}) == "echo four"
        finally:
            close_mcp_sessions()
            second.kill()
    finally:
        relay.target = original
        if first.proc.poll() is None:
            first.kill()


@pytest.mark.parametrize("message", ["backend busy", "Connection closed"])
def test_a_servers_own_error_reply_keeps_the_connection(relay, message):
    assert _call(relay.url, "echo", {"text": "one"}) == "echo one"
    session = next(iter(mcp_client._mcp_sessions.values()))
    failed = _call(relay.url, "server_error", {"message": message})
    assert failed.startswith("Error:") and message in failed, failed
    assert _call(relay.url, "echo", {"text": "two"}) == "echo two"
    assert list(mcp_client._mcp_sessions.values()) == [session], "the session was replaced"
