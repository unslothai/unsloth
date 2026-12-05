# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An approval prompt nobody answers must not keep `unsloth cluster pair` from exiting."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_SCRIPT = textwrap.dedent(
    """
    import asyncio, sys, threading
    sys.path.insert(0, sys.argv[1])
    from unsloth_cli.commands.cluster import prompt_in_background

    never = threading.Event()

    def unanswered_prompt(name):
        never.wait()  # the owner walked away from the terminal
        return True

    async def main():
        await asyncio.wait_for(prompt_in_background(unanswered_prompt, "desk"), 0.3)

    try:
        asyncio.run(main())
    except asyncio.TimeoutError:
        print("timed out")
    """
)


def test_a_timed_out_prompt_does_not_hold_the_command_open() -> None:
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT, str(REPO)],
        capture_output = True,
        text = True,
        timeout = 60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "timed out"
    assert time.monotonic() - started < 30


@pytest.mark.parametrize(
    ("answer", "expected"), [(lambda: True, True), (lambda: False, False)], ids = ["yes", "no"]
)
def test_the_owners_answer_reaches_the_pairing_window(answer, expected) -> None:
    import asyncio

    from unsloth_cli.commands.cluster import prompt_in_background

    async def main():
        return await prompt_in_background(answer)

    assert asyncio.run(main()) is expected


def test_a_prompt_that_raises_is_a_refusal_not_a_hang() -> None:
    import asyncio

    from studio.cluster_link import pairing
    from unsloth_cli.commands.cluster import prompt_in_background

    def broken():
        raise EOFError  # stdin closed

    async def main():
        with pytest.raises(EOFError):
            await pairing._ask(lambda name, words: prompt_in_background(broken), "desk", None)

    asyncio.run(main())


_CLI = "import sys; sys.argv[0] = 'unsloth'; from unsloth_cli import app; app()"


@pytest.mark.skipif(sys.platform == "win32", reason = "needs a pseudo-terminal")
def test_ctrl_c_at_the_prompt_on_a_terminal_ends_the_command(tmp_path) -> None:
    """On a terminal the prompt's thread holds stdin while it waits, and a normal exit waits for it."""
    pytest.importorskip("cryptography")
    import os
    import pty
    import re
    import select
    import signal
    import socket

    def env(state: Path) -> dict:
        return dict(
            os.environ,
            UNSLOTH_CLUSTER_STATE_DIR = str(state),
            UNSLOTH_CLUSTER_RUN_DIR = str(state / "run"),
            UNSLOTH_CLUSTER_TAILNET = "0",
            PYTHONPATH = str(REPO),
        )

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    terminal, child_end = pty.openpty()
    master = subprocess.Popen(
        [sys.executable, "-c", _CLI, "cluster", "pair", "--addr", "127.0.0.1", "--port", str(port)],
        env = env(tmp_path / "master"),
        stdin = child_end,
        stdout = child_end,
        stderr = child_end,
        cwd = str(REPO),
        start_new_session = True,
    )
    os.close(child_end)
    worker = None
    seen = b""

    def read_until(pattern: bytes, seconds: float):
        nonlocal seen
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            found = re.search(pattern, seen)
            if found:
                return found
            if select.select([terminal], [], [], 0.2)[0]:
                try:
                    seen += os.read(terminal, 65536)
                except OSError:
                    break
            elif master.poll() is not None:
                break
        return re.search(pattern, seen)

    try:
        code = read_until(rb"unsloth-pair-\d\.[A-Za-z0-9_\-=]+", 60)
        assert code, seen
        worker = subprocess.Popen(
            [sys.executable, "-c", _CLI, "cluster", "join", "--token-stdin", "--name", "desk"],
            env = env(tmp_path / "worker"),
            stdin = subprocess.PIPE,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            cwd = str(REPO),
        )
        worker.stdin.write(code.group(0) + b"\n")
        worker.stdin.close()
        assert read_until(rb"desk wants to join", 60), seen
        master.send_signal(signal.SIGINT)
        assert read_until(rb"Pairing cancelled", 30), seen
        assert master.wait(timeout = 20) == 1
    finally:
        for proc in (master, worker):
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
        os.close(terminal)
