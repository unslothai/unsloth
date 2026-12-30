# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
import sys

import pytest

from core.inference import tools

NOTHING = "(no output)"


@pytest.fixture(params = [False, True], ids = ["sandboxed", "full access"])
def run(request, tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))

    def call(code, **kwargs):
        result = tools._python_exec(code, disable_sandbox = request.param, **kwargs)
        assert not list(tmp_path.glob("studio_exec_*"))
        return result

    return call


@pytest.mark.parametrize(
    "code, shown",
    [
        ("numbers = [69, 6, 22]\ntotal = sum(numbers)\ntotal", "97"),
        ("x = 3\n(\n    x\n    + 4\n)", "7"),
        ("'a\\nb'", "a\nb"),
        ("'\u00fc \u4e2d'", "\u00fc \u4e2d"),
        ("['a']", "['a']"),
        ("0", "0"),
        ("'a\\ud800'", "a?"),
        ("\ufeffx = 4\nx", "4"),
        ("__name__, len(__import__('sys').argv)", "('__main__', 1)"),
        ("from __future__ import annotations\ndef f(a: B): ...\nf.__annotations__", "{'a': 'B'}"),
        ("import sys\nclass A: ...\nsys.modules[A.__module__].A is A", "True"),
    ],
)
def test_the_last_value_is_shown(run, code, shown):
    assert run(code) == shown


@pytest.mark.parametrize(
    "code, shown",
    [
        ("x = 5", NOTHING),
        ("None", NOTHING),
        ("[].append(1)", NOTHING),
        ("if __name__ == '__main__':\n    5", NOTHING),
        ("import io\nio.StringIO().write('abc')", NOTHING),
        ("class A:\n    def __repr__(self): raise ValueError\nA()", NOTHING),
        ("print('hi')\n5", "hi\n"),
        ("class A:\n    def __repr__(self): raise SystemExit(4)\nA()", NOTHING),
        ("class A:\n    def __repr__(self): print('side')\nprint('hi')\nA()", "hi\n"),
        ("import sys\nsys.stderr.write('a')\nw = sys.stdout.write\nw('b')\nw('c')\n5", "abc"),
        pytest.param(
            "import subprocess\nsubprocess.run(['echo', '1'])",
            "1\n",
            marks = pytest.mark.skipif(sys.platform == "win32", reason = "no echo program"),
        ),
        ("import sys\nsys.exit(3)\n5", "Exit code 3:\n"),
    ],
)
def test_every_other_script_answers_as_before(run, code, shown):
    assert run(code).replace("\r\n", "\n") == shown


def test_only_a_script_that_ends_with_a_value_is_started_differently():
    assert tools._ends_with_a_value("x = 1\nx")
    for code in ("print(1)", "x = 1", "open('a').write('b')", "def f(): ...", "x = = 1", "#", ""):
        assert not tools._ends_with_a_value(code)


@pytest.mark.parametrize("last", ["(x /\n  0)", "f()", "raise_late()"])
def test_a_traceback_reads_as_if_the_script_ran_alone(run, last):
    head = "x = 1\ndef f():\n    return x / 0\ndef raise_late():\n    return f()\n\n"

    def without_name(text):
        return re.sub(r'File ".*studio_exec_\w+\.py"', "File", text)

    # The assigned form takes the ordinary path; only the column markers differ.
    ran, plain = (without_name(run(head + code)) for code in (last, f"y = {last}"))
    drop = re.compile(r"^\s*[~^ ]+$\n?", re.M)
    first = last.splitlines()[0]
    assert drop.sub("", ran) == drop.sub("", plain).replace(f"y = {first}", first)
    assert ran.startswith("Exit code 1:") and "_unsloth_last_value" not in ran


def test_no_module_is_loaded_that_a_file_of_the_user_could_shadow(run):
    s = "__import__('sys')"
    names = f"sorted(set({s}.modules) - {{'__main__', *{s}.builtin_module_names}})"
    assert run(names) == run(f"print({names})").rstrip("\r\n")


def test_a_long_value_is_cut_like_any_output(run):
    shown, printed = run("'z' * 60000"), run("print('z' * 60000, end = '')")
    assert shown == printed and len(shown) < 60000


@pytest.mark.skipif(sys.platform == "win32", reason = "symlinks need rights on Windows")
@pytest.mark.parametrize("make", ["symlink", "link"])
def test_a_file_put_in_the_scripts_place_is_not_read(run, tmp_path, make):
    (tmp_path / "other").write_text("x" * 200 + "\n# 'not yours'\n")
    code = f"import os\nos.remove(__file__)\nos.{make}('other', __file__)\n5"
    assert "not yours" not in run(code)


@pytest.mark.parametrize("left", ["'mine'", "[" + "0," * 50 + "]", "zz", "ff"])
def test_what_a_script_writes_behind_itself_is_never_parsed(run, left, monkeypatch):
    monkeypatch.setattr(tools.ast, "literal_eval", None)
    assert run(f"import os\nopen(__file__, 'a').write({left!r})\nNone") == NOTHING


@pytest.mark.skipif(not hasattr(os, "fork"), reason = "no fork on Windows")
def test_a_forked_child_does_not_hide_the_value_of_its_parent(run):
    for wait in ("if pid: os.waitpid(pid, 0)", "if not pid: time.sleep(0.3)"):
        code = f"import os, time\npid = os.fork()\n{wait}\n'parent' if pid else 'child'"
        assert run(code) == "parent"


def test_the_page_hears_the_value_too(run):
    heard = []
    assert run("1 + 1", output_callback = heard.append) == "2"
    assert heard == ["2"]


def test_a_failing_listener_does_not_lose_the_value(run):
    def fail(_text):
        raise RuntimeError

    assert run("1 + 1", output_callback = fail) == "2"


def test_a_started_process_can_still_import_the_script(run):
    code = (
        "import multiprocessing as mp\ngot = 0\ndef work(q): q.put(41)\n"
        "if __name__ == '__main__':\n    c = mp.get_context('spawn')\n    q = c.Queue()\n"
        "    p = c.Process(target = work, args = (q,))\n    p.start()\n    got = q.get(timeout = 60)\n"
        "    p.join()\ngot + 1"
    )
    result = run(code)
    if "PermissionError" in result or "semaphore" in result.lower():
        pytest.skip("this sandbox allows no semaphores")
    assert result == "42", result


def test_a_script_that_keeps_a_copy_of_its_output_keeps_all_of_it(run):
    code = (
        "import sys\nkept = []\nold = sys.stdout.write\ndef tee(text):\n    kept.append(text)\n"
        "    return old(text)\nsys.stdout.write = tee\nprint('a')\nprint('b')\n"
        "sys.stdout.write = old\nprint(''.join(kept).split())\nlen(kept)"
    )
    assert run(code).split("\n")[:3] == ["a", "b", "['a', 'b']"]


def test_a_warning_above_the_script_does_not_name_the_helper(run, monkeypatch):
    # Importing Studio's main in an earlier test sets this, and a full access script inherits it.
    monkeypatch.delenv("PYTHONWARNINGS", raising = False)
    shown = run("import warnings\nwarnings.warn('old name', stacklevel = 2)\n5")
    assert "old name" in shown and "_unsloth_last_value" not in shown and "exec(" not in shown


def test_wide_frame_preview_is_bounded_and_reports_shape(run):
    pytest.importorskip("pandas")
    code = "import pandas as pd\ntable = pd.DataFrame([range(56)] * 65).add_prefix('field_')\n"
    preview = run(code + "table", timeout = 120)
    table = json.loads(preview)
    assert table["type"] == "studio.table.v1"
    assert table["shape"] == [65, 56]
    assert table["columns"] == [f"field_{i}" for i in range(50)]
    assert 0 < len(table["rows"]) <= 60
    assert len(preview) <= 9700
    for i, row in enumerate(table["rows"]):
        assert row == [str(i), *map(str, range(50))]
    # A display option changes the printed representation, not the underlying data.
    altered = run(code + "pd.set_option('display.max_columns', 4)\ntable", timeout = 120)
    assert json.loads(altered) == table


def test_an_emoji_frame_fits_the_preview_the_page_accepts(run):
    pytest.importorskip("pandas")
    code = (
        "import pandas as pd\n"
        "text = 'Loved this so much, will buy again! 😍🔥🎉👏 Shipping was quick and the box was perfect 😀👍'\n"
        "pd.DataFrame({'title': [text] * 60, 'review': [text] * 60})"
    )
    preview = run(code, timeout = 120)
    table = json.loads(preview)
    assert table["shape"] == [60, 2] and table["rows"]
    # tool-output-text.ts measures the text in UTF-16 units.
    assert len(preview.encode("utf-16-le")) // 2 <= 9700


def test_a_wide_first_row_drops_columns_instead_of_the_row(run):
    pytest.importorskip("pandas")
    code = (
        "import pandas as pd\npd.DataFrame({f'{i:02}' + 'c' * 78: ['v' * 120] for i in range(50)})"
    )
    table = json.loads(run(code, timeout = 120))
    assert table["shape"] == [1, 50]
    assert len(table["rows"]) == 1
    assert len(table["rows"][0]) == len(table["columns"]) + 1 == len(table["dtypes"]) + 1 > 10


def test_control_characters_in_a_cell_are_escaped(run):
    pytest.importorskip("pandas")
    preview = run(
        "import pandas as pd\npd.DataFrame({'quote': ['\\x93Hi\\x9d', '\\x7f']})", timeout = 120
    )
    assert not any(0x7F <= ord(char) < 0xA0 for char in preview)
    assert [row[1] for row in json.loads(preview)["rows"]] == ["\x93Hi\x9d", "\x7f"]
