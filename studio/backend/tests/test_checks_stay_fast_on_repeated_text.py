# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Text a model repeats must not keep the server busy: `re` holds the interpreter lock, so one slow pattern stops
every other request. Limits are CPU seconds, far above what is needed and far below what the old patterns took."""

import signal
import time

import pytest

from core.external_import import cursor
from core.inference import llama_cpp, tools
from core.rag import document_query
from core.research import citations

LIMIT = 2.0


@pytest.fixture(autouse = True)
def _stop_a_pattern_that_never_ends():
    """`re` looks for signals, so a pattern that would run for hours fails its test instead of holding the run."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def stop(*_):
        raise TimeoutError("still matching after 30 s")

    before = signal.signal(signal.SIGALRM, stop)
    signal.alarm(30)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, before)


def _seconds(check, *args, **kwargs):
    began = time.process_time()
    check(*args, **kwargs)
    return time.process_time() - began


@pytest.mark.parametrize(
    "command",
    [
        "echo hi; " + "<<< " * 17,
        "echo hi; " + "<< " * 17,
        "nice " + "-n " * 36 + "$",
        "xargs " + "-n 1 -P " * 12 + "$",
        "echo hi" + "\n" * 8000 + "x",
        "echo hi;" + "> then " * 2500,
        "echo hi" + ">>\n<0  " * 2500,
        "echo hi; " + ">> a={ " * 2500,
        "echo hi; " + "nice -n { " * 2500 + "`a`",
        "case y in " + "$(" * 8000,
    ],
    ids = [
        "here strings",
        "here documents",
        "value flags",
        "flags and values",
        "blank lines",
        "keyword targets",
        "targets on the next line",
        "targets or assignments",
        "wrappers in braces",
        "unclosed substitutions in a case",
    ],
)
def test_blocked_command_scan(command):
    assert _seconds(tools._scan_blocked_shell_words, command) < LIMIT


@pytest.mark.parametrize(
    "name",
    [
        "_BLOCKED_WORD_RE",
        "_BLOCKED_WORD_RE_WITH_ASSIGNMENTS",
        "_DIRECTORY_MOVE_RE",
        "_SHELL_FUNCTION_RE",
        "_LISTENER_PY_MODULE_RE",
        "_LISTENER_BIN_AT_CMD_RE",
        "_BARE_TRUNCATING_REDIRECT_RE",
        "_PROC_SUBST_EXEC_RE",
        "_NETWORK_CLIENT_AT_CMD_RE",
        "_OPENSSL_NETWORK_RE",
        "_COMMAND_SUBST_AT_CMD_RE",
        "_BARE_VAR_AS_COMMAND_RE",
        "_VAR_EXECUTED_AS_COMMAND_RE",
        "_PKG_REMOVE_AT_CMD_RE",
        "_CURL_AT_CMD_RE",
        "_WGET_AT_CMD_RE",
    ],
)
def test_command_position_patterns_read_blank_lines_once(name):
    assert _seconds(getattr(tools, name).findall, "echo" + "\n" * 20000 + "x") < LIMIT


def test_sensitive_path_check():
    assert _seconds(tools._command_references_sensitive, "ls " + "[" * 20000) < LIMIT


def test_report_links():
    source = {"url": "https://example.com/a", "title": "A"}
    assert _seconds(citations._validate_report, "[" * 40000, [source], []) < LIMIT
    report = citations._validate_report("[[ see [A](https://example.com/a) [x] ]", [source], [])
    assert "https://example.com/a" in report


def test_fence_check_on_an_indented_line():
    assert _seconds(llama_cpp._has_unclosed_code_fence, "a\n" + " " * 24000 + "b") < LIMIT


def test_document_question_and_cursor_files_with_blank_lines():
    question = "Summarize all documents." + "\n" * 16000
    assert _seconds(document_query.requested_document_set_size, question) < LIMIT
    assert _seconds(cursor._LISTED_FILE.findall, "\n" * 24000) < LIMIT
    assert cursor._LISTED_FILE.findall("\n\n  1. a.png \n\n\t2. b c.png\n") == ["a.png", "b c.png"]


@pytest.mark.parametrize(
    "command",
    [
        "echo a\n\n \n  mkfs /dev/sda",
        "x >a 2>&1 <b; >a 2>&1 <b $(echo mkfs) /dev/sda",
        "<<< >> $(echo mkfs) /dev/sda",
        "a=1 >>\nout nice -n 5 -n $(echo mkfs) /dev/sda",
        "nice -n\n5 -5 env -u A B=c `echo mkfs` /dev/sda",
        "nice\n\n  env $(echo mkfs) /dev/sda",
        "case x in\nx) >out $(echo mkfs) /dev/sda;; esac",
        "find . -exec nice $(echo mkfs) {} +",
        "c=mkfs; env -u A nice -n 5 $c /dev/sda",
        "coproc N $(echo mkfs) /dev/sda",
        "coproc nice -n 5 $(echo mkfs) /dev/sda",
        "a=1 >out b=2 $(echo mkfs) /dev/sda",
    ],
)
def test_a_blocked_command_is_still_found_behind_its_prefix(command):
    assert "mkfs" in tools._scan_blocked_shell_words(command, posix = True)


def test_every_word_that_can_be_the_command_is_read():
    """The first one may only be the target of the operator."""
    assert "mkfs" in tools._scan_blocked_shell_words("<< `mkfs` `a` b", posix = True)
    assert "mkfs" in tools._scan_blocked_shell_words("<< `a` `mkfs` b", posix = True)


@pytest.mark.parametrize("row", ["<<< a ", ">a ", "a=1 ", ">\nb ", "nice -n 5 ", ">> a={ "])
def test_a_prefix_of_any_length_hides_nothing(row):
    command = "echo; " + row * 2000 + "$(echo mkfs) /dev/sda"
    assert "mkfs" in tools._scan_blocked_shell_words(command, posix = True)


@pytest.mark.parametrize(
    "body",
    [
        "> quoted text\n",
        "1 2 3 4\n",
        "- item\n",
        "<td> x </td>\n",
        "A=1\n",
        "a=1 b=2 ",
        ">\n",
        "0.5 1.5\n",
    ],
)
def test_a_long_data_file_is_not_refused(body):
    command = "cat > notes.txt <<'EOF'\n# distance time\n" + body * 2000 + "\nEOF\necho $(date)"
    assert not tools._scan_blocked_shell_words(command, posix = True)
