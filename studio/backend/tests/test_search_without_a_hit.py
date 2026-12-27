# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import shutil
import sys

import pytest

from core.inference.tool_loop_controller import ToolCallDecision, ToolLoopController, is_tool_error
from core.inference.tools import _bash_exec, _exit_one_as_answer

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("grep"), reason = "runs the commands in bash"
)
NONE, DIFFER, FALSE = (
    "The last search found no match (exit code 1)",
    "The compared files differ (exit code 1)",
    "The last test is false (exit code 1)",
)


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "a.txt").write_text("one\ntwo\n")
    (tmp_path / "b.txt").write_text("one\nthree\n")
    return tmp_path


def _run(command, folder):
    return _bash_exec(f"cd {folder}\n{command}", disable_sandbox = True, timeout = 20)


@pytest.mark.parametrize(
    "command, expected",
    [
        ("grep nine a.txt", f"{NONE}."),
        ("grep -c nine a.txt", f"{NONE}:\n0\n"),
        ("grep nine a.txt;", f"{NONE}."),
        ("grep nine a.txt # nothing\n\n", f"{NONE}."),
        ("cat a.txt | grep nine", f"{NONE}."),
        ("grep one a.txt | grep nine", f"{NONE}."),
        ("LC_ALL=C grep nine a.txt", f"{NONE}."),
        ("cd . && grep nine a.txt", f"{NONE}."),
        ("grep -q nine a.txt && echo yes", f"{NONE}."),
        ("grep nine a.txt || grep ten a.txt", f"{NONE}."),
        ("head -1 a.txt; grep nine a.txt", f"{NONE}:\none\n"),
        ("grep nine a.txt 2>/dev/null", f"{NONE}."),
        ("cat a.txt b.txt | tail -1\ngrep 'nine; exit' a.txt", f"{NONE}:\nthree\n"),
        ("diff a.txt b.txt", f"{DIFFER}:\n2c2\n< two\n---\n> three\n"),
        ("cmp -s a.txt b.txt", f"{DIFFER}."),
        ("test -f c.txt", f"{FALSE}."),
        ("[ 1 = 2 ] && echo same", f"{FALSE}."),
        ("[[ -d c ]]", f"{FALSE}."),
        ("cat a.txt | \\\n  grep nine", f"{NONE}."),
        ("cat a.txt |\n  grep nine", f"{NONE}."),
        ("grep nine a.txt > out.txt 2>&1", f"{NONE}."),
        ("pgrep -f 'no[-]such-program-F'", f"{NONE}."),
        ("grep nine <<< one", f"{NONE}."),
        ("for f in a.txt b.txt; do cat $f; done | grep nine", f"{NONE}."),
    ],
)
def test_the_answer_no_is_no_failure(command, expected, folder):
    result = _run(command, folder)
    assert result == expected and not is_tool_error(result)


@pytest.mark.parametrize(
    "command",
    [
        "false",
        "python3 -c 'raise SystemExit(1)'",
        "python3 -c 'raise SystemExit(1)' && grep one a.txt",
        "grep one a.txt && false",
        "cat c.txt",
        "test -f a.txt && cat c.txt",
        "test -f c.txt && grep nine a.txt",
        "! grep one a.txt",
        "if grep -q one a.txt; then false; fi",
        "grep -q nine a.txt || exit 1",
        "grep nine a.txt; exit 1",
        "set -e; false; grep nine a.txt",
        "set -o pipefail; grep nine a.txt | head",
        "(grep nine a.txt)",
        "grep nine a.txt | cat; false",
        "false\n",
        "cd c 2>/dev/null && grep nine a.txt",
        "cd c && grep nine a.txt",
        "f() { false; }; f",
        "for x in 1; do grep nine a.txt; done",
        "bash -c 'grep nine a.txt; false'",
        "'my grep' x; false",
        "cat <<X | false\ngrep a b\nX",
        "sort nofile | grep one a.txt | false",
        "python3 -c 'raise SystemExit(1)' &&\n grep one a.txt",
        "! cat a.txt | grep one",
        "time ! cat a.txt | grep one",
        "! { cat a.txt; } | grep one",
        "false && for f in a.txt; do cat $f; done | grep nine",
        "grep one < missing",
        "grep one a.txt 2>/dev/null < missing",
        "grep one a.txt > no/out",
        "> grep false",
        "2>/dev/null cd c && grep nine a.txt",
        "printf x; cd c && grep nine a.txt",
        "printf '%d' x 2>/dev/null && grep one a.txt",
        "function grep { false; }\ngrep one a.txt",
        "false `echo a; grep one a.txt`",
        "false ${x:-a; grep one a.txt}",
        "echo 'set -o pipefail' > s; . ./s; false | grep one a.txt",
        "false; \\\nset -o pipefail; false | grep one a.txt",
        "grep one $((1/0))",
        "pgrep -F missing",
        "pgrep --pidfile=missing 2>/dev/null",
    ],
)
def test_what_may_be_a_failure_stays_one(command, folder):
    result = _run(command, folder)
    assert result.startswith("Exit code ") and is_tool_error(result), result


@pytest.mark.parametrize("command", ["grep one missing.txt", "grep '[' a.txt", "diff a.txt c.txt"])
def test_an_error_of_the_search_stays_a_failure(command, folder):
    assert _run(command, folder).startswith("Exit code 2:")


@pytest.mark.parametrize(
    "command", ["", " ; ", "&&", "grep 'a", "grep a $(", "<<", "|" * 50, "x" * 5000]
)
def test_an_unreadable_line_claims_nothing(command):
    assert _exit_one_as_answer(command, "", {}) == ""


def test_a_sandbox_that_did_not_start_is_no_answer():
    said = "bwrap: Creating new namespace failed: Operation not permitted\n"
    assert _exit_one_as_answer("grep a b", "", {}) and not _exit_one_as_answer("grep a b", said, {})


@pytest.mark.parametrize(
    "name, value", [("SHELLOPTS", "pipefail"), ("BASH_FUNC_grep%%", "() { false; }")]
)
def test_what_the_shell_inherits_counts(name, value, folder, monkeypatch):
    monkeypatch.setenv(name, value)
    assert _run("false | grep one a.txt", folder).startswith("Exit code 1:")


def test_searches_without_a_hit_do_not_end_a_run_but_the_same_one_does():
    def run(words):
        loop = ToolLoopController(tools = [{"type": "function", "function": {"name": "terminal"}}])
        for number, word in enumerate(words):
            command = {"command": f"grep {word} a.txt"}
            decision = ToolCallDecision("execute", "terminal", command, f"c{number}", key = word)
            sent = loop.record_result(decision, f"{NONE}.").model_message()["content"]
            assert sent.startswith(NONE) and "encountered an issue" not in sent
            if loop.force_final_answer:
                return number + 1
        return 0

    assert run(f"w{n}" for n in range(40)) == 0
    assert run(["w"] * 400) > 10
