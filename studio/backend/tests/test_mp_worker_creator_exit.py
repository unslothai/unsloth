# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A spawned worker (the LTX-2.5 text encoder's launch path) must exit when its creator exits
through os._exit or a kill, which skip multiprocessing's atexit reap of daemon children. On macOS
there is no PR_SET_PDEATHSIG, so the orphan kept the driver's captured stdout pipe open and
subprocess.run never returned. CPU only; a stub replaces the Gemma load."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time

import pytest

import utils.process_lifetime as pl

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PARENT = textwrap.dedent(
    """
    import os, signal, sys
    sys.path.insert(0, {backend!r})
    import utils.process_lifetime as pl
    if {no_pdeathsig!r}:
        pl._is_linux = lambda: False  # also runs in the spawned child (__mp_main__), as on macOS / Windows

    def stub_worker(*, cmd_queue, resp_queue, config):
        resp_queue.put({{"type": "ready"}})
        while True:  # the same blocking loop as run_text_encoder_worker
            msg = cmd_queue.get()
            if not isinstance(msg, dict) or msg.get("type") == "shutdown":
                return

    if __name__ != "__main__":
        import core.inference.video_ltx25_te_worker as worker
        worker.run_text_encoder_worker = stub_worker
    else:
        from core.inference.video_ltx25 import Ltx25TextEncoderClient
        client = Ltx25TextEncoderClient(
            repo = "x", hf_token = None, cache_dir = None, local_files_only = True,
            device = "cpu", dtype = "bfloat16", resident = False, venv_dir = "",
        )
        client.start()
        client._resp.get(timeout = 120)
        with open({pidfile!r}, "w") as fh:
            fh.write(str(client._proc.pid))
        if {mode!r} == "os_exit":
            os._exit(0)
        os.kill(os.getpid(), signal.SIGKILL)
    """
)


def _alive(pid: int) -> bool:
    psutil = pytest.importorskip("psutil")
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.skipif(sys.platform == "win32", reason = "SIGKILL / fork-free POSIX harness")
@pytest.mark.parametrize("no_pdeathsig", [False, True], ids = ["native", "no_pdeathsig"])
@pytest.mark.parametrize("mode", ["os_exit", "sigkill"])
def test_text_encoder_worker_exits_with_its_creator(tmp_path, mode, no_pdeathsig):
    pidfile = str(tmp_path / "child.pid")
    script = tmp_path / "parent.py"
    script.write_text(
        _PARENT.format(backend = BACKEND, no_pdeathsig = no_pdeathsig, pidfile = pidfile, mode = mode)
    )
    began = time.monotonic()
    try:
        # capture_output as the report's driver did: an orphan holding the pipe blocks this call.
        subprocess.run([sys.executable, str(script)], cwd = BACKEND, capture_output = True, timeout = 90)
    finally:
        pid = int(open(pidfile).read()) if os.path.exists(pidfile) else None
        survivor = pid is not None and _alive(pid)
        if survivor:
            os.kill(pid, 9)
    assert pid is not None, "the encoder worker never reported ready"
    deadline = time.monotonic() + 10
    while pid and _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not survivor, "the encoder worker outlived its creator and held the driver's stdout pipe"
    assert time.monotonic() - began < 60


class _SentinelParent:
    def __init__(self, sentinel):
        self.pid, self.sentinel = 4242, sentinel

    def is_alive(self):
        return True


def _creator_sentinel():
    """(sentinel, end_creator, cleanup) in the form multiprocessing's own sentinel takes on this OS: a pipe read end
    on POSIX, a process handle on Windows (where wait() reads integers as native handles, not CRT fds)."""
    if sys.platform == "win32":
        import subprocess

        proc = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin = subprocess.PIPE
        )

        def end():
            proc.stdin.close()
            proc.wait(10)

        def cleanup():
            if proc.poll() is None:
                proc.kill()
                proc.wait(10)

        return int(proc._handle), end, cleanup
    read_fd, write_fd = os.pipe()
    state = {"w": write_fd}

    def end():
        os.close(state.pop("w"))

    def cleanup():
        if "w" in state:
            os.close(state.pop("w"))
        os.close(read_fd)

    return read_fd, end, cleanup


def test_bind_watches_the_creator_off_linux(monkeypatch):
    import multiprocessing
    import threading

    sentinel, end_creator, cleanup = _creator_sentinel()
    exited = threading.Event()
    monkeypatch.setattr(pl, "_is_linux", lambda: False)
    monkeypatch.setattr(pl.os, "_exit", lambda code: exited.set())
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: _SentinelParent(sentinel))
    try:
        pl.bind_current_process_to_parent_lifetime()
        assert not exited.wait(0.3), "exited while the creator is alive"
        end_creator()
        assert exited.wait(5), "no exit after the creator went away"
    finally:
        cleanup()


def test_bind_without_a_sentinel_is_a_no_op_off_linux(monkeypatch):
    import multiprocessing

    monkeypatch.setattr(pl, "_is_linux", lambda: False)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    pl.bind_current_process_to_parent_lifetime()
