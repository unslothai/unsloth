# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Out of memory, the Linux kernel must end a tool's program, not Studio or the model server."""

import builtins
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import uuid

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import tool_tasks, tools

linux_only = pytest.mark.skipif(sys.platform != "linux", reason = "a mark for the Linux kernel")

# The program itself, then one it starts. The sleep: Studio writes the mark after the start.
SHELL = "sleep 1; read a < /proc/self/oom_score_adj; echo own $a; sh -c 'read a < /proc/self/oom_score_adj; echo child $a'"
PYTHON = f"import subprocess, time\ntime.sleep(1)\nprint('own', open('/proc/self/oom_score_adj').read(), flush = True)\nsubprocess.run(['sh', '-c', {SHELL.split('echo own $a; ')[1]!r}])"


def _own():
    return Path("/proc/self/oom_score_adj").read_text(encoding = "ascii").strip()


@linux_only
@pytest.mark.parametrize("full_access", [False, True])
@pytest.mark.parametrize(
    "name, arguments", [("terminal", {"command": SHELL}), ("python", {"code": PYTHON})]
)
def test_a_tool_and_what_it_starts_end_first(name, arguments, full_access):
    before = _own()
    out = tools.execute_tool(name, arguments, disable_sandbox = full_access, timeout = 60)
    assert out.split() == ["own", "1000", "child", "1000"], out
    assert _own() == before


@linux_only
def test_a_background_task_ends_first():
    thread_id = f"test-first-{uuid.uuid4().hex[:10]}"
    try:
        out = tools.execute_tool(
            "terminal",
            {"command": f"sleep 2; {SHELL}"},
            disable_sandbox = True,
            timeout = 1,
            thread_id = thread_id,
            background_tasks = True,
        )
        assert "moved to the background" in out, out
        task = tool_tasks.thread_tasks(thread_id)[0]
        assert task.done.wait(20)
        out = tools.execute_tool("background_task", {"task_id": task.label}, thread_id = thread_id)
        assert "own 1000" in out and "child 1000" in out, out
    finally:
        tool_tasks.stop_threads([thread_id], by = "chat_deleted")


@linux_only
def test_what_has_already_started_ends_first():
    proc = subprocess.Popen(
        ["sh", "-c", "sleep 60 & echo $!; wait"], stdout = subprocess.PIPE, text = True
    )
    child = int(proc.stdout.readline())
    try:
        tools._end_tool_first(proc.pid)
        for pid in (proc.pid, child):
            assert Path(f"/proc/{pid}/oom_score_adj").read_text(encoding = "ascii") == "1000\n"
    finally:
        os.kill(child, 9)
        proc.wait()
        proc.stdout.close()


@linux_only
def test_a_program_studio_did_not_start_is_not_marked():
    # What /proc shows when an id was used again, or belongs to another container.
    proc = subprocess.Popen(
        ["sh", "-c", "sleep 60 & echo $!; wait"], stdout = subprocess.PIPE, text = True
    )
    stranger = int(proc.stdout.readline())
    try:
        tools._end_tool_first(stranger)
        assert Path(f"/proc/{stranger}/oom_score_adj").read_text(encoding = "ascii").strip() == _own()
    finally:
        os.kill(stranger, 9)
        proc.wait()
        proc.stdout.close()


@linux_only
def test_a_system_that_refuses_the_mark_changes_nothing(monkeypatch):
    real = builtins.open

    def refuse(file, *args, **kwargs):
        if str(file).endswith("oom_score_adj"):
            raise PermissionError
        return real(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", refuse)
    assert tools.execute_tool("terminal", {"command": "echo hi"}, timeout = 60).strip() == "hi"


@linux_only
def test_a_program_the_first_mark_missed_gets_the_second(monkeypatch):
    real, seen = tools._end_tool_first, []

    def late(pid):
        seen.append(pid)
        if len(seen) > 1:
            real(pid)

    monkeypatch.setattr(tools, "_end_tool_first", late)
    out = tools.execute_tool("terminal", {"command": SHELL}, timeout = 60)
    assert out.split() == ["own", "1000", "child", "1000"], out


@linux_only
def test_a_program_that_is_gone_changes_nothing():
    proc = subprocess.Popen(["true"])
    proc.wait()
    tools._cap_tool_memory(proc, None, True)
    tools._end_tool_first_again(proc)


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_only_linux_is_marked(monkeypatch, platform):
    opened = []
    monkeypatch.setattr(tools.sys, "platform", platform)
    monkeypatch.setattr(builtins, "open", lambda *args, **kwargs: opened.append(args))
    tools._cap_tool_memory(SimpleNamespace(pid = 1), None, False)
    assert opened == []
