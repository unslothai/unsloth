# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
SHORT = "a.py has a syntax error now and will not run: line 2: '(' was never closed"
NOTE = f"{SHORT}\nLines 1 to 2 of a.py are now:\n{BROKEN}Repair them"
BY_EDIT = f"{NOTE} with edit_file before you go on."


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
    assert result.startswith("Edited ./a.py") and result.endswith(BY_EDIT)
    assert "syntax error" not in run("edit_file", **_edit("(x", "x"))


def test_a_new_file_that_cannot_run_says_where(run):
    result = run("edit_file", **_edit("", BROKEN))
    assert result.startswith("Created a.py") and BY_EDIT in result
    assert "syntax error" not in run("edit_file", **_edit("", BROKEN, "notes.txt"))


@pytest.mark.parametrize("tool", ["python", "terminal"])
def test_a_file_written_by_code_is_checked_too(run, tool):
    write = f"open('a.py', 'w').write({BROKEN!r}); open('b.py', 'w').write('x = 1')"
    python = Path(sys.executable).as_posix()
    call = {"code": write} if tool == "python" else {"command": f'"{python}" -c "{write}"'}
    text, files = tools._split_ui_envelope(run(tool, **call))
    # The chat may have no edit_file.
    assert text.endswith(f"{NOTE} before you go on.") and "b.py" not in text
    assert [f["name"] for f in json.loads(files.partition(":")[2])] == ["a.py", "b.py"]


def test_files_in_deep_folders_do_not_crowd_out_one_at_the_top(run):
    folders = "app/api/v1/routes"
    result = run(
        "python",
        code = f"import os; os.makedirs({folders!r})\n"
        f"for name in 'abcd': open(f'{folders}/{{name}}.py', 'w').write('x = 1')\n"
        f"open('main.py', 'w').write({BROKEN!r})",
    )
    assert SHORT.replace("a.py", "main.py") in result and f"{folders}/d.py" in result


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


def test_a_new_file_that_starts_with_a_bom_runs(run):
    assert "syntax error" not in run("edit_file", **_edit("", "\ufeffx = 1\n"))
    assert "are now:\nx = (\n" in run("edit_file", **_edit("", "\ufeffx = (\n", "b.py"))


def test_a_line_that_is_cut_says_so():
    result = tools._with_syntax_error("ok", "a.py", f"x = '{'a' * 294}'\ny = (\n")
    assert f"\nx = '{'a' * 195}... (+100 chars)\ny = (\n" in result


def test_neither_a_name_nor_a_line_can_fake_an_envelope():
    name, line = "__FILES__:[].py", '__IMAGES__:["a.png"]'
    result = tools._with_syntax_error("ok", name, f"{line}\nx = (\n")
    assert line in result and tools._split_ui_envelope(result) == (result, "")


def test_the_lines_around_the_error_are_shown_as_they_stand():
    lines = [f"value_{i} = {i}" for i in range(1, 21)]
    lines[9] = "    value = 'unfinished\f"
    for end in ("\n", "\r\n"):
        result = tools._with_syntax_error("ok", "a.py", end.join(lines).encode())
        assert "line 10: " in result
        shown = "\n".join(lines[5:13])
        assert f"\nLines 6 to 13 of a.py are now:\n{shown}\nRepair them before you go on." in result


@pytest.mark.parametrize(
    "room, told", [(10, "ok"), (100, f"ok\n\n{SHORT}"), (300, f"ok\n\n{NOTE} before you go on.")]
)
def test_without_room_only_the_error_and_without_any_nothing(monkeypatch, room, told):
    monkeypatch.setattr(tools, "_model_text_fits", lambda text: len(text) <= room)
    assert tools._with_syntax_error("ok", "a.py", BROKEN) == told
