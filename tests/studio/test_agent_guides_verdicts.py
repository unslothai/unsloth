# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""agent-guides-drive.sh must not blame the recipe for a failure that is not the recipe's."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "agent-guides-drive.sh"


def _source() -> str:
    return SCRIPT.read_text(encoding = "utf-8")


def _block(name: str) -> str:
    """A shell function's body, by brace depth."""
    source = _source()
    start = source.index(f"{name}() {{")
    depth, i = 0, start
    while i < len(source):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[start : i + 1]
        i += 1
    raise AssertionError(f"{name}() never closes")


def test_run_timed_does_not_speak_for_its_callers() -> None:
    """run_timed must not promise judgement on assertions, since three callers treat a cap as fatal."""
    body = _block("run_timed")
    assert "judging the turn on its assertions" not in body, (
        "run_timed still promises the caller will judge on assertions; three "
        "callers treat a timeout as fatal instead, and the reader sees both"
    )
    # It must still say the cap was hit, or a stall reads as an ordinary non-zero exit.
    assert "did not exit within" in body


def test_a_timed_out_connection_is_not_reported_as_recipe_drift() -> None:
    """A timed-out turn means the launch command was fine, so guide_fail is the wrong reporter."""
    source = _source()
    connection = source[source.index("\n  connection)") :]
    connection = connection[: connection.index("\n  file-edit)")]

    timed_out = re.search(
        r'if \[ "\$\{TIMED_OUT:-0\}" = 1 \](.*?); then(.*?)\n    fi', connection, re.DOTALL
    )
    assert timed_out, "the connection case no longer distinguishes a timeout from a non-zero exit"
    condition, branch = timed_out.group(1), timed_out.group(2)

    assert "guide_fail" not in branch, (
        "a timed-out connection still goes through guide_fail, which states that "
        "the documented flow drifted -- the one thing a cap does not show"
    )
    assert "not implicated" in branch, "the message does not clear the recipe it used to blame"
    # Still fatal: a recipe that printed a banner then blocked on a prompt must not pass.
    assert "exit 1" in branch, (
        "a timed-out connection must stay fatal; assert_reply cannot tell a "
        "finished reply from a startup banner"
    )
    # The only allowed narrowing is the agent's end-of-run marker, which a banner cannot print.
    assert condition.strip() in ("", '&& [ "${TURN_DONE:-0}" != 1 ]'), (
        "the connection cap may only be narrowed by TURN_DONE, which run_timed "
        f"sets solely on an end-of-run marker; found {condition.strip()!r}"
    )


def test_only_a_marker_can_excuse_a_connection_cap() -> None:
    """TURN_DONE is set only by the agent's own end-of-run marker, or any hang would waive the guard."""
    body = _block("run_timed")
    assert body.count("TURN_DONE=1") == body.count(
        'grep -qF -- "$TURN_DONE_RE"'
    ), "run_timed sets TURN_DONE somewhere that does not first match the marker"
    source = _source()
    declared = re.findall(r"TURN_DONE_RE='([^']*)'", source)
    assert declared == [
        "ended with stopReason="
    ], f"unexpected end-of-run markers declared: {declared}"


def test_a_non_zero_exit_is_still_drift() -> None:
    """A launch command that exits non-zero on its own is real drift and must still be reported."""
    source = _source()
    connection = source[source.index("\n  connection)") :]
    connection = connection[: connection.index("\n  file-edit)")]
    assert re.search(
        r'\[ "\$rc" -eq 0 \] \|\| guide_fail', connection
    ), "a non-zero exit from the launch command no longer reports drift"


def test_guide_fail_still_names_the_recipe() -> None:
    """It is the right message for the case it is now reserved for."""
    body = _block("guide_fail")
    assert "guide drift" in body and "CONNECT_REF" in body


def test_opencode_v2_guide_moves_standalone_after_run() -> None:
    """Appending run to the bare V2 recipe must keep standalone a run option."""
    body = _block("invoke_via_connect")
    assert '[[ "$cmd" == *" --standalone" ]]' in body
    assert 'set -- run --standalone "${@:2}"' in body


@pytest.mark.parametrize(
    "mode,scenario,success",
    [
        ("connection", "banner", False),
        ("connection", "echo", False),
        ("connection", "pong", True),
        ("file-edit", "narrate", False),
        ("file-edit", "execute", True),
        ("resume", "noise", False),
        ("resume", "recall", True),
        ("resume", "pi", True),
        ("attribution-ab", "graphs", False),
        ("attribution-ab", "cli-error", False),
        ("attribution-ab", "miss", False),
        ("attribution-ab", "reuse", True),
    ],
)
def test_agent_evidence(tmp_path, mode, scenario, success):
    scripts = tmp_path / ".github" / "scripts"
    scripts.mkdir(parents = True)
    for name in (SCRIPT.name, "assert-prompt-cache.sh"):
        shutil.copy(SCRIPT.with_name(name), scripts / name)
    (tmp_path / "llama-test.log").touch()
    binary = tmp_path / "unsloth"
    binary.write_text(
        r"""#!/bin/bash
if [[ "$SCENARIO" = pi ]]; then
    store="$HOME/pi-agent"
    if [[ "$*" == *--no-launch* ]]; then
        echo "export PI_CODING_AGENT_DIR=$store"
        echo pi
        exit 0
    fi
    [[ "$*" == *--persist* ]] || exit 0
else
    store="$HOME/.claude"
fi
if [[ "$*" != *--no-launch* ]]; then
    mkdir -p "$store"
    if [[ "$*" == *--continue* ]]; then
        if [[ "$SCENARIO" = noise ]]; then echo "forgot"; else cat "$store/session"; fi
    else
        echo "$*" | grep -oE 'PLATYPUS[0-9]+' > "$store/session"
        echo OK
    fi
    exit 0
fi
echo 'export ANTHROPIC_AUTH_TOKEN=fixture'
echo 'export CLAUDE_CODE_ATTRIBUTION_HEADER=0'
echo '{"env": {"CLAUDE_CODE_ATTRIBUTION_HEADER": "0"}}' > "$HOME/settings.json"
echo "claude --settings $HOME/settings.json"
"""
    )
    binary.chmod(0o755)
    client = tmp_path / "claude"
    client.write_text(
        r"""#!/bin/bash
case "$SCENARIO" in
  banner) echo "Preparing dependencies..." ;;
  echo) echo "${!#}" ;;
  pong) printf '\033[32mpong\033[0m\n' ;;
  narrate|execute)
    if [[ "$*" != *--continue* ]]; then
      echo 'print("Hello")' > hello.py
    elif [[ "$SCENARIO" = narrate ]]; then
      echo 'I expect Hello'
    else
      python3 hello.py
    fi ;;
  cli-error) exit 7 ;;
  graphs) echo 'graphs reused = 19' >> "$HOME/llama-test.log" ;;
  *)
    cached=0
    if [[ "$*" == *--continue* && ( "$SCENARIO" = reuse || "$2" = "$HOME/settings.json" ) ]]; then
      cached=2048
    fi
    printf '{"type":"result","is_error":false,"result":"pong","usage":{"output_tokens":2,"input_tokens":23,"cache_read_input_tokens":%d}}\n' "$cached" ;;
esac
"""
    )
    client.chmod(0o755)
    result = subprocess.run(
        ["bash", scripts / SCRIPT.name, mode, "pi" if scenario == "pi" else "claude"],
        cwd = tmp_path,
        env = dict(
            PATH = str(tmp_path) + os.pathsep + os.environ["PATH"],
            HOME = str(tmp_path),
            TMPDIR = str(tmp_path),
            UNSLOTH_LLAMA_LOG_DIR = str(tmp_path),
            UNSLOTH_BASE_URL = "http://127.0.0.1",
            UNSLOTH_API_KEY = "fixture",
            UNSLOTH_MODEL_ID = "local",
            SCENARIO = scenario,
        ),
        capture_output = True,
        text = True,
        timeout = 15,
    )
    assert result.returncode == (0 if success else 1), result.stdout + result.stderr


@pytest.mark.parametrize("cached,expected", [(0, 1), (1, 1), (64, 0), (93, 1)])
def test_cache_probe_requires_substantial_reuse(tmp_path, cached, expected):
    curl = tmp_path / "curl"
    curl.write_text(
        """#!/bin/bash
echo '{"choices":[{"message":{"content":"Paris"}}],"usage":{
  "prompt_tokens":92,"prompt_tokens_details":{"cached_tokens":'"$CACHED"'}}}'
"""
    )
    curl.chmod(0o755)
    result = subprocess.run(
        ["bash", SCRIPT.with_name("assert-prompt-cache.sh"), "api", "http://127.0.0.1", "fixture"],
        env = dict(PATH = str(tmp_path) + os.pathsep + os.environ["PATH"], CACHED = str(cached)),
        timeout = 10,
    )
    assert result.returncode == expected
