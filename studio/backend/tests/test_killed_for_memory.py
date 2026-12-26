# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A program the Linux kernel killed for memory says so; every other SIGKILL leaves the same code and gets no line."""

import itertools
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
import uuid

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import tool_tasks, tools

LINE = "[The program was killed, most often because it used too much memory.]\n"
linux_only = pytest.mark.skipif(
    sys.platform != "linux", reason = "only Linux counts kills for memory"
)


@pytest.fixture
def killed(monkeypatch):
    """The kernel counts one more kill for memory at every look."""
    count = itertools.count(5)
    monkeypatch.setattr(tools, "_oom_kills", lambda: next(count))


@pytest.fixture
def not_killed(monkeypatch):
    monkeypatch.setattr(tools, "_oom_kills", lambda: 5)


@pytest.fixture
def thread_id():
    tid = f"test-killed-{uuid.uuid4().hex[:10]}"
    yield tid
    tool_tasks.stop_threads([tid], by = "chat_deleted")


def _run(
    name,
    text,
    *,
    sandbox = False,
    **kwargs,
):
    arguments = {"command" if name == "terminal" else "code": text}
    return tools.execute_tool(
        name, arguments, disable_sandbox = not sandbox, **{"timeout": 60, **kwargs}
    )


def _background(command, thread_id):
    out = _run("terminal", command, timeout = 1, thread_id = thread_id, background_tasks = True)
    assert "moved to the background" in out, out
    return tool_tasks.thread_tasks(thread_id)[0]


# What the kernel does to the program, done here by the program itself.
_DIES = [
    ("terminal", "echo step 1; kill -9 $$", -9),
    ("terminal", "bash -c 'echo step 1; kill -9 $$'; exit $?", 137),
    ("python", "import os\nprint('step 1', flush = True)\nos.kill(os.getpid(), 9)", -9),
]


@linux_only
@pytest.mark.parametrize("name, text, code", _DIES)
def test_a_kill_for_memory_is_named(killed, name, text, code):
    out = _run(name, text)
    assert out.startswith(f"Exit code {code}:\n{LINE}"), out
    assert "step 1" in out


@linux_only
@pytest.mark.parametrize(
    "name, text, code",
    [*_DIES, ("terminal", "timeout -s KILL 1 sleep 9", -9), ("terminal", "exit 137", 137)],
)
def test_a_command_that_kills_itself_gets_no_line(not_killed, name, text, code):
    out = _run(name, text)
    assert out.startswith(f"Exit code {code}:"), out
    assert "was killed" not in out


@linux_only
def test_the_sandbox_cpu_limit_gets_no_line(not_killed, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_CPU_S", "1")
    out = _run("python", "for i in range(10**9): pass", sandbox = True)
    assert out.startswith(("Exit code -9:", "Exit code 137:")), out
    assert "was killed" not in out


@linux_only
def test_the_time_limit_and_stop_get_no_line(killed):
    assert "was killed" not in _run("terminal", "sleep 20", timeout = 1)
    stop = threading.Event()
    threading.Timer(1, stop.set).start()
    assert _run("terminal", "sleep 20", cancel_event = stop) == "Execution cancelled."


@linux_only
def test_a_background_task_ends_with_the_same_line(killed, thread_id):
    task = _background("sleep 2; kill -9 $$", thread_id)
    assert task.done.wait(20)
    assert (task.exit_code, task.note) == (-9, LINE.strip())
    assert LINE.strip() in tools.execute_tool(
        "background_task", {"task_id": task.label}, thread_id = thread_id
    )


@linux_only
@pytest.mark.parametrize("by", ["user", "model", "chat_deleted", "shutdown"])
def test_a_stopped_background_task_gets_no_line(killed, thread_id, by):
    task = _background("sleep 20", thread_id)
    task.stop(by)
    assert task.done.wait(20)
    assert (task.exit_code, task.note) == (-9, "")


@linux_only
def test_the_background_time_limit_gets_no_line(killed, thread_id, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_BACKGROUND_TASK_MAX_S", "3")
    task = _background("sleep 20", thread_id)
    assert task.done.wait(20)
    assert (task.stopped_by, task.exit_code, task.note) == ("ceiling", -9, "")


@pytest.mark.parametrize("code", [0, 1, 9, -15, 143, 139])
def test_another_exit_code_gets_no_line(killed, code):
    assert tools._killed_note(SimpleNamespace(returncode = code, _unsloth_oom_kills = 0)) == ""


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_no_line_where_the_system_gives_no_sign(killed, monkeypatch, platform):
    proc = SimpleNamespace(returncode = -9)
    monkeypatch.setattr(tools.sys, "platform", platform)
    tools._cap_tool_memory(proc, None, False)
    assert tools._killed_note(proc) == ""


def test_an_unreadable_count_gets_no_line(monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError

    monkeypatch.setattr("builtins.open", refuse)
    assert tools._oom_kills() is None
    assert tools._killed_note(SimpleNamespace(returncode = -9, _unsloth_oom_kills = None)) == ""
    assert tools._killed_note(SimpleNamespace(returncode = -9, _unsloth_oom_kills = 3)) == ""


@linux_only
def test_the_kernel_count_is_read():
    before = tools._oom_kills()
    assert isinstance(before, int)
    subprocess.run(["bash", "-c", "kill -9 $$"], check = False)
    assert tools._oom_kills() >= before
