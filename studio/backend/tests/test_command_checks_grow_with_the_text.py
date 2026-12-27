# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The checks before a command take time in step with its length, whatever it repeats."""

import fnmatch
import random
import time

import pytest

from core.inference import self_kill_guard, tools

OPENERS = [
    *(
        "$[a[",
        "${a[",
        "x=$[a[ ",
        "$((",
        "((",
        "${",
        "${a#",
        "${a#*:}",
        "${a/*/[case ",
        "$(",
        '"$(',
        "`",
        "`ls` ",
        "[",
        "[a]",
        "a*",
        "?a",
    ),
    *(
        "case ",
        "; case ",
        "in case ",
        "case in ",
        "case a in a) ",
        "if ",
        "coproc ",
        "xargs ",
        "eval ",
    ),
    *("'", '"', "$'", "\\", "a\\\n", "<<E ", "<(", "{", "; ", "# ", "\n", "a=", "a=b ", "/"),
]
CHECKS = {
    "blocked": lambda text: tools._find_blocked_commands(text, posix = True),
    "question": lambda text: tools.is_high_risk_tool_call("terminal", {"command": text}),
    "host paths": lambda text: tools._reaches_host_paths("terminal", text),
    "guard": self_kill_guard.kills_studio,
}


def _seconds(check, text):
    """CPU time, so a busy machine does not count."""
    start = time.process_time()
    check(text)
    return time.process_time() - start


@pytest.mark.parametrize("name", CHECKS)
@pytest.mark.parametrize("opener", OPENERS)
def test_twice_the_text_is_not_four_times_the_work(name, opener):
    check = CHECKS[name]
    if _seconds(check, opener * 4000) < 0.2:
        return
    # The best of two; a repeat more keeps a remembered answer out.
    times = [
        min(_seconds(check, opener * (repeats + turn)) for turn in (1, 2))
        for repeats in (1000, 2000, 4000)
    ]
    assert times[2] < 3 * times[1], times


def test_a_glob_matches_the_same_names_as_before():
    rng = random.Random(3)
    names = tools._BLOCKED_COMMANDS | tools._EXEC_FLAG_FORWARDING_COMMANDS
    matching = 0
    for _ in range(3000):
        word = "".join(
            rng.choice(["[" + c, "[" + c + "]", "[" + c + "x]", c, c, "?", "*"]) for c in "find"
        )
        expected = {name for name in names if fnmatch.fnmatchcase(name, word)}
        matching += bool(expected)
        if tools._is_unresolved_command_glob(word):
            assert tools._names_matching_glob(names, word) == expected, word
    assert matching > 300


def test_the_case_regions_are_the_same_as_before():
    rng = random.Random(4)
    words = ["case ", "in ", "esac ", "a) ", "; ", "x", "CASE ", "In ", "\n", "ins ", "incase "]
    found = 0
    for _ in range(3000):
        text = "".join(rng.choices(words, k = rng.randint(0, 12)))
        expected = [region.span(1) for region in tools._CASE_REGION_RE.finditer(text)]
        found += bool(expected)
        assert [region.span(1) for region in tools._case_regions(text)] == expected, text
    assert found > 300
