# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An edit that fails shows the model what it needs for the next one."""

import re
import sys
import time
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from core.inference import tools
from core.inference.nearest_text import nearest_text
from core.inference.tools import execute_tool

WORDS = '''"""Words."""


def slugify(text: str) -> str:
    """Lower case, one dash for every run of other characters."""
    out = re.sub(r"[^a-z0-9]+", "-", text.lower())
    return out.strip("-")


def is_palindrome(text: str) -> bool:
    """Case and everything that is not a letter or digit is ignored."""
    kept = [c for c in text.lower() if c.isalnum()]
    return kept == kept[::-1]
''' + "".join(f"\n\ndef number_{n}() -> int:\n    return {n}\n" for n in range(60))


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(tmp_path))
    (tmp_path / "words.py").write_text(WORDS)
    return tmp_path


def _edit(
    *edits,
    path = "words.py",
    session_id = "t",
) -> str:
    entries = [{"old_string": old, "new_string": new} for old, new in edits]
    return execute_tool("edit_file", {"path": path, "edits": entries}, session_id = session_id)


def test_a_miss_shows_the_nearest_text_so_the_next_edit_can_copy_it(workdir):
    remembered = '    out = re.sub("[^a-z0-9]+", "-", text.lower())\n    return out.strip("-_")\n'
    result = _edit((remembered, "    return text\n"))
    assert result.startswith("Error: edit 1's 'old_string' was not found in words.py.")
    assert "Nothing was written." in result and (workdir / "words.py").read_text() == WORDS
    assert "Nearest to edit 1 in the file, lines 5-8:" in result
    copied = '    out = re.sub(r"[^a-z0-9]+", "-", text.lower())\n    return out.strip("-")'
    assert copied in result
    assert "1 replacement" in _edit((copied, "    return text"))


def test_a_new_file_is_kept_when_the_same_call_edits_it_too(workdir):
    result = _edit(("", "a = 1\nb = 2\n"), ("b = 3", ""), path = "new.py")
    assert (
        result.startswith("Created new.py") and (workdir / "new.py").read_text() == "a = 1\nb = 2\n"
    )
    assert "The other 1 edit(s) of this call were not made." in result
    # A file that is there already still stays as it is.
    result = _edit(("", "c = 3\n"), ("b = 2", "b = 4"), path = "new.py")
    assert "already exists" in result and (workdir / "new.py").read_text() == "a = 1\nb = 2\n"


def test_every_edit_without_a_match_is_named_at_once(workdir):
    result = _edit(
        ("def slugify(text) -> str:", "x"),
        ("    return kept == kept[::-1]", "y"),
        ("def is_palindrome(text) -> bool:", "z"),
    )
    assert "edit 1's 'old_string' was not found" in result and "Not found either: edit 3." in result
    assert "def slugify(text: str) -> str:" in result
    assert "def is_palindrome(text: str) -> bool:" in result
    assert "Nearest to edit 2" not in result


def test_a_text_like_nothing_in_the_file_shows_what_the_file_holds(workdir):
    result = _edit(("SELECT account FROM ledger WHERE owner = 7", "x"))
    assert "Nothing in the file is like it." in result and "Nearest" not in result
    number = WORDS.split("\n").index("def slugify(text: str) -> str:") + 1
    assert f"\n{number}: def slugify(text: str) -> str:" in result
    assert "    return" not in result


def test_what_a_long_file_holds_stays_short(workdir):
    from core.inference import tools

    lines = "\n".join(f"value_{n} = {n}" for n in range(5000))
    shown = tools._edit_outline(lines, "values.py")
    assert shown.endswith("\n...") and len(shown) < 1800 and "5000 lines" in shown
    assert tools._edit_outline("  a\n  b", "x.txt").startswith("Read the file and copy")


def test_a_whole_new_version_is_kept_and_can_be_put_in_place(workdir):
    sent = WORDS.replace("def slugify", "def slug")
    result = _edit(("", sent))
    assert "already exists" in result and (workdir / "words.py").read_text() == WORDS
    command = re.search(r"`(cp [^`]+)`", result)
    if command is None:
        assert not tools._posix_tools_available()
        return
    ran = execute_tool("terminal", {"command": command.group(1)}, session_id = "t")
    assert (workdir / "words.py").read_text() == sent, ran


def test_the_command_names_a_file_in_a_folder_with_spaces(workdir):
    folder = workdir / "my game"
    folder.mkdir()
    (folder / "words.py").write_text(WORDS)
    result = _edit(("", WORDS + "\n# more\n"), path = "my game/words.py")
    if tools._posix_tools_available():
        assert "'my game/words.py'` in the terminal" in result


def test_a_new_version_of_a_part_shows_the_part_and_no_way_to_lose_the_rest(workdir):
    part = 'def is_palindrome(text):\n    """Ignores case."""\n    kept = [c for c in text.lower()]\n    return kept == kept[::-1]\n'
    result = _edit(("", part))
    assert "already exists" in result and "cp " not in result
    assert "Nearest to what you sent in the file" in result
    assert "def is_palindrome(text: str) -> bool:" in result


def test_a_create_of_what_is_there_already_says_so(workdir):
    result = _edit(("", WORDS))
    assert "It already holds exactly what you sent." in result
    assert not (workdir / tools._SPILL_DIR).exists()


def test_a_project_gets_no_hidden_folder(workdir):
    session = f"{tools._PROJECT_SESSION_PREFIX}abc"
    result = _edit(("", WORDS + "\n# more\n"), session_id = session)
    assert "write the file with python" in result
    assert not (workdir / tools._SPILL_DIR).exists()


def test_what_is_shown_stays_small(workdir):
    long = WORDS.replace("return 41", "return 40 + 1")
    result = _edit((long, "x"))
    assert "return 41" in result
    assert len(result) < 2600
    (workdir / "one_line.js").write_text("var a=1;" * 5000)
    result = _edit(("var a=1;" * 4000 + "var b=2;", "x"), path = "one_line.js")
    assert len(result) < 2600


def test_the_nearest_text_is_none_without_a_likeness():
    assert nearest_text("alpha beta\n", "") is None
    assert nearest_text("", "alpha") is None
    assert nearest_text("alpha beta\n", "gamma delta") is None
    assert nearest_text("alpha beta", "alpha beta gamma") == (1, 1, "alpha beta")


def test_the_nearest_text_is_the_best_of_several():
    text = "\n".join(f"value_{n} = compute(value_{n - 1}, step={n})" for n in range(1, 200))
    near = nearest_text(text, "value_77 = compute(value_76, 77)")
    assert near.first <= 77 <= near.last and near.last - near.first == 2


def test_the_search_takes_no_time_on_a_large_file():
    text = "\n".join(f"def f{n}(a, b):\n    return a + b * {n}\n" for n in range(20000))
    started = time.perf_counter()
    near = nearest_text(text, "def f777(a):\n    return a + b * 777")
    assert "f777" in near.text
    assert time.perf_counter() - started < 5
