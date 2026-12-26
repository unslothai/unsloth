# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A cut `sed -n 'A,Bp' FILE` names the next lines of FILE, and only FILE."""

import re

import pytest

from core.inference import tools

pytestmark = pytest.mark.skipif(not tools._posix_tools_available(), reason = "needs sed")
_LINES = [f"line {n} of the document" for n in range(1, 1301)]


@pytest.fixture
def run(tmp_path, tmp_path_factory, monkeypatch):
    records = str(tmp_path_factory.mktemp("records"))
    monkeypatch.setattr(tools, "_get_workdir", lambda *_a, **_k: str(tmp_path))
    monkeypatch.setattr(tools, "_spill_records_dir", lambda: records)
    monkeypatch.setattr(tools, "_tool_result_char_budget", lambda *_a, **_k: 4000)
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
    (tmp_path / "document.txt").write_text("\n".join(_LINES) + "\n")
    return lambda command: tools._bash_exec(command, session_id = "s", disable_sandbox = True)


def _next(out):
    return re.search(r"continue with:\n  (.*)\)", out)[1]


@pytest.mark.parametrize("last", ["1200", "$"])
@pytest.mark.parametrize("quote", ["'", '"', ""])
def test_following_the_hint_reads_every_line_once(run, last, quote):
    if last == "$" and quote != "'":
        pytest.skip("the shell expands $p")
    command, read = f"sed -n {quote}807,{last}p{quote} document.txt", []
    for _ in range(20):
        out = run(command)
        read += out.split("\n\n... (truncated")[0].splitlines()
        if "continue with" not in out:
            break
        command = _next(out)
        assert command.endswith(" document.txt")
        # Named beside it, the saved copy is read with the numbers of the file.
        assert tools._SPILL_DIR not in out
    assert read == _LINES[806 : None if last == "$" else 1200]


@pytest.mark.parametrize(
    "command",
    [
        "cat document.txt",
        "sed -n '807,1200p' document.txt | cat",
        "sed -n '807,1200p' document.txt document.txt",
        "echo; sed -n '807,1200p' document.txt",
        "sed -n '807,1200p' document.txt; false",
        "sed -n '807,1200p' *.txt",
    ],
)
def test_any_other_command_goes_on_in_the_saved_output(run, command):
    assert tools._SPILL_DIR in _next(run(command))
