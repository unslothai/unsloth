# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A call that leaves a Python file unable to run says so, whichever tool wrote the file."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import tools

BROKEN = "def f(x):\n    return (x\n"
NOTE = "a.py has a syntax error now and will not run: line 2: '(' was never closed\n    return (x"


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    return lambda tool, **arguments: tools.execute_tool(
        tool, arguments, session_id = "s", disable_sandbox = True
    )


def _edit(
    old,
    new,
    path = "a.py",
):
    return {"path": path, "edits": [{"old_string": old, "new_string": new}]}


def test_an_edit_that_breaks_the_file_says_where(run, tmp_path):
    assert "syntax error" not in run("edit_file", **_edit("", "def f(x):\n    return x\n"))
    result = run("edit_file", **_edit("return x", "return (x"))
    assert result.startswith("Edited ./a.py") and result.endswith(NOTE)
    assert "syntax error" not in run("edit_file", **_edit("(x", "x"))


def test_a_new_file_that_cannot_run_says_where(run):
    result = run("edit_file", **_edit("", BROKEN))
    assert result.startswith("Created a.py") and NOTE in result
    assert "syntax error" not in run("edit_file", **_edit("", BROKEN, "notes.txt"))


@pytest.mark.parametrize("tool", ["python", "terminal"])
def test_a_file_written_by_code_is_checked_too(run, tool):
    write = f"open('a.py', 'w').write({BROKEN!r}); open('b.py', 'w').write('x = 1')"
    call = {"code": write} if tool == "python" else {"command": f'{sys.executable} -c "{write}"'}
    text, files = tools._split_ui_envelope(run(tool, **call))
    assert text.endswith(NOTE) and "b.py" not in text
    assert [f["name"] for f in json.loads(files.partition(":")[2])] == ["a.py", "b.py"]


def test_a_traceback_is_not_said_twice(run):
    result = run(
        "python", code = f"open('a.py', 'w').write({BROKEN!r}); import runpy; runpy.run_path('a.py')"
    )
    assert "SyntaxError" in result and "will not run" not in result


@pytest.mark.skipif(sys.platform == "win32", reason = "links and pipes")
def test_only_plain_files_inside_the_workdir_are_read(tmp_path):
    inside, outside = tmp_path / "in", tmp_path / "out"
    inside.mkdir(), outside.mkdir()
    (outside / "a.py").write_text("private (")
    os.symlink(outside / "a.py", inside / "a.py")
    os.symlink(outside, inside / "sub")
    os.mkfifo(inside / "pipe.py")
    pipe = os.open(inside / "pipe.py", os.O_RDWR)
    os.write(pipe, b"private (")
    for name in ("a.py", "sub/a.py", "pipe.py", "gone.py"):
        envelope = f'\n__FILES__:[{{"name": "{name}", "size": 9}}]'
        assert tools._with_changed_files("ok", envelope, str(inside)) == "ok" + envelope
    os.close(pipe)


@pytest.mark.parametrize(
    "source", ["(" * 5000, "x = 1\0", "x = (" + " " * 300_000], ids = ["deep", "nul", "long"]
)
def test_a_file_that_cannot_be_checked_changes_nothing(source):
    result = tools._with_syntax_error("ok", "a.py", source)
    assert result == "ok" or result.startswith("ok\n\na.py has a syntax error")


def test_an_error_without_a_line_names_none():
    result = tools._with_syntax_error("ok", "a.py", b"# coding: nope\nx = 1\n")
    assert result.endswith("will not run: unknown encoding: nope")


def test_no_room_no_note(monkeypatch):
    monkeypatch.setattr(tools, "_model_text_fits", lambda text: len(text) <= 10)
    assert tools._with_syntax_error("ok", "a.py", BROKEN) == "ok"
