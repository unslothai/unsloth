# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Repeated tool tags, and long runs of name characters beside one, do not hold up the check of an answer. The chat's
display filter runs in the server's main loop, so a slow check stops every other stream too."""

import random
import time

import pytest

from core import tool_healing
from core.inference import llama_cpp, safetensors_agentic, tool_call_parser
from routes import inference

NAMES = {"terminal", "web_search"}
CHARS = 32_000
RUNS = ["a-", "a", "a.", "_", "-", "-a", "1-", " ", "\n", " \n", "a ", "- a"]
HEADS = [
    "",
    "x[ARGS] ",
    "[TOOL_CALLS]",
    "[TOOL_CALLS] marks a call. ",
    "<function=",
    "</function> ",
]
HEADS += ["[TOOL_CALLS]a[CALL_ID]", "<tool_call>", "<|tool_call_begin|>", "`"]
CHECKS = {
    "display pattern": lambda text: inference._TOOL_XML_RE.sub("", text),
    "closed display pattern": lambda text: inference._TOOL_XML_CLOSED_RE.sub("", text),
    "display": lambda text: inference._strip_tool_xml_for_display(
        text, auto_heal_tool_calls = True, enabled_tool_names = NAMES
    ),
    "held": lambda text: inference._pending_mention_cut(text, NAMES),
    "healing": lambda text: tool_healing.strip_tool_patterns(text, tool_healing._TOOL_ALL_PATS),
    "parser": lambda text: tool_call_parser.parse_tool_calls_from_text(text),
    "strip": lambda text: tool_call_parser.strip_tool_markup(
        text, final = True, enabled_tool_names = NAMES
    ),
    "llama.cpp": lambda text: list(llama_cpp._GGUF_REHEARSAL_ARGS_RE.finditer(text)),
    "transformers": lambda text: list(safetensors_agentic._REHEARSAL_RENDER_NAME_RE.finditer(text)),
}


@pytest.mark.parametrize("check", CHECKS.values(), ids = CHECKS)
def test_a_long_run_is_checked_quickly(check):
    slow = {}
    for head in HEADS:
        for run in RUNS:
            text = (head + run * CHARS)[:CHARS]
            start = time.perf_counter()
            check(text)
            took = time.perf_counter() - start
            if took > 4:
                slow[head, run] = round(took, 1)
    assert not slow


def test_a_name_is_found_as_before():
    call = '[ARGS]{"q": "x"}'
    for name in ("web_search", "mcp__notes__find-all", "a" * 128):
        for text in (f"See {name}{call}", f"--{name}{call}", f"({name}{call})"):
            found = tool_healing._REHEARSAL_RE.search(text)
            assert found.group(1) == name and text[found.start() :].startswith(name)


PARTS = [
    "[",
    "{",
    "]",
    "}",
    '"',
    "\\",
    '\\"',
    "a",
    " ",
    "[TOOL_CALLS][",
    "[TOOL_CALLS]a{",
    "x[ARGS]{",
]


@pytest.mark.parametrize(
    "opener",
    ["[TOOL_CALLS][", '[TOOL_CALLS][{"', "[TOOL_CALLS]a{}{", "[TOOL_CALLS]a[ARGS]{", "<tool_call>"],
)
def test_an_answer_of_openers_is_shown_without_long_waits(opener):
    strip = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = NAMES)
    text, shown, start = "Next:\n", "", time.perf_counter()
    for _ in range(4000 // len(opener)):
        for piece in (opener[: len(opener) // 2], opener[len(opener) // 2 :]):
            text += piece
            shown = strip.strip(inference._hold_pending_mention(text, True, NAMES))
    assert time.perf_counter() - start < 8
    assert shown.startswith("Next:")


def test_one_pass_finds_the_ends_that_a_scan_from_each_opener_finds():
    rng = random.Random(5)
    for _ in range(4000):
        text = "".join(rng.choice(PARTS) for _ in range(rng.randint(1, 28)))
        for at, char in enumerate(text):
            if char == "[":
                ends = tool_healing._span_ends(text, at, tool_healing._ARRAY_SKIP_RE)
                for i, end in ends.items():
                    if text[i] == "[":
                        assert end == tool_healing._balanced_bracket_end(text, i), (text, i)
            elif char == "{":
                ends = tool_healing._span_ends(text, at, tool_healing._OBJECT_SKIP_RE)
                for i, end in ends.items():
                    assert end == tool_healing._balanced_json_span(text, i), (text, i)
