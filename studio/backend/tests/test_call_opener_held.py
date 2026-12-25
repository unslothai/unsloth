# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A raw call after text leaves nothing of its opener behind, however the stream is cut; other text comes out whole."""

import time

import pytest

from routes.inference import (
    _held_mention_display,
    _hold_pending_mention,
    _pending_mention_cut,
    _ReasoningSpanGuard,
    _StreamingDisplayStrip,
    _strip_tool_xml_for_display,
)

NAMES = {"terminal", "web_search"}
TEXT = "Now the next step:\n\n"
CALLS = {
    "mistral": '[TOOL_CALLS]terminal[ARGS]{"command": "ls"}',
    "mistral array": '[TOOL_CALLS] [{"name": "terminal", "arguments": {"command": "ls"}}]',
    "qwen": "<tool_call>\n<function=terminal>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
    "json": '<tool_call>\n{"name": "terminal", "arguments": {"command": "ls"}}\n</tool_call>',
    "function": "<function=terminal><parameter=command>ls</parameter></function>",
    "gemma": '<|tool_call>call:terminal{command:<|"|>ls<|"|>}<tool_call|>',
    "python tag": '<|python_tag|>{"name": "terminal", "parameters": {"command": "ls"}}',
    "deepseek": "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>terminal<｜tool▁sep｜>"
    '{"command": "ls"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>',
    "minimax": '<minimax:tool_call>\n<invoke name="terminal">\n<parameter name="command">ls</parameter>\n'
    "</invoke>\n</minimax:tool_call>",
    "glm": "<tool_call>terminal\n<arg_key>command</arg_key>\n<arg_value>ls</arg_value>\n</tool_call>",
    "lfm": "<|tool_call_start|>[terminal(command='ls')]<|tool_call_end|>",
}
PROSE = [
    "[TOOL_CALLS] marks a call, then comes the tool's name.",
    "Mistral writes [TOOL_CALLS]\n\nand then a list.",
    "It ends with [TOOL_CALLS]",
    "It ends with [TOOL_CALLS] ",
    "Write `[TOOL_CALLS]` or `<function=name>` first.",
    "```\n[TOOL_CALLS]\n```\nis the opener.",
    "Half an opener: <function=",
    "Half an opener: <function=ter",
    "#include <functional>\n#include <tool.h>",
    "a < b, list[0], [link](https://example.com) and <div class='x'>text</div>",
    "It ends with a bracket [",
    "It ends with <",
]


def _chat(text, cuts):
    strip, shown = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = NAMES), ""
    for cut in cuts:
        clean = strip.strip(_hold_pending_mention(text[:cut], True, NAMES))
        shown += clean[len(shown) :]
    left = _held_mention_display(strip, text, True, NAMES)
    return shown if left is None else shown + left[len(shown) :]


def _messages(text, cuts):
    guard, shown = _ReasoningSpanGuard(), ""
    options = dict(auto_heal_tool_calls = True, enabled_tool_names = NAMES)
    for cut in cuts:
        shown += guard.strip(text[:cut], **options)[len(shown) :]
    return shown + guard.strip(text, hold = False, **options)[len(shown) :]


@pytest.mark.parametrize("route", [_chat, _messages])
@pytest.mark.parametrize("call", CALLS.values(), ids = CALLS)
def test_no_cut_leaves_a_part_of_the_call(route, call):
    text = TEXT + call
    assert route(text, range(1, len(text) + 1)) == TEXT
    for cut in range(len(TEXT), len(text) + 1):
        assert route(text, [len(TEXT), cut, len(text)]) == TEXT


@pytest.mark.parametrize("route", [_chat, _messages])
@pytest.mark.parametrize("text", PROSE)
def test_text_that_is_no_call_comes_out_whole(route, text):
    assert (
        _strip_tool_xml_for_display(text, auto_heal_tool_calls = True, enabled_tool_names = NAMES)
        == text
    )
    for step in range(1, 9):
        assert route(text, [*range(step, len(text), step), len(text)]) == text


def test_ordinary_text_is_not_held():
    text = "A list[int] of 3 < 5 items, see [the docs](https://example.com) and <b>this</b>. " * 20
    held = [
        n - cut for n in range(len(text)) if (cut := _pending_mention_cut(text[:n], NAMES)) >= 0
    ]
    # Only a bracket that has just arrived, until the next character.
    assert max(held) == 1 and len(held) == text.count("<") + text.count("[")


def test_with_auto_heal_off_nothing_is_held():
    assert _hold_pending_mention("Next: [TOOL_CALLS]", False, NAMES) == "Next: [TOOL_CALLS]"


@pytest.mark.parametrize("route", [_chat, _messages])
@pytest.mark.parametrize(
    "call",
    [
        '[TOOL_CALLS]mcp.search[ARGS]{"q": "x"}',
        '[TOOL_CALLS]mcp.search{"q": "x',
        '[TOOL_CALLS]terminal [ARGS]{"command": "ls"}',
        '[TOOL_CALLS]terminal[CALL_ID]abc[ARGS]{"command": "ls"}',
    ],
)
def test_every_call_shape_the_parser_runs_stays_hidden(route, call):
    text = TEXT + call
    assert route(text, range(1, len(text) + 1)) == TEXT


@pytest.mark.parametrize(
    "text",
    [
        "See <|tool<|tool twice.",
        "See `[<|toolterminal` here.",
        "[TOOL_CALLS] marks. Then [TOOL_CALLS] a.b is text.",
    ],
)
def test_a_held_opener_is_never_released_and_held_again(text):
    cuts = [
        n if (cut := _pending_mention_cut(text[:n], NAMES)) < 0 else cut
        for n in range(1, len(text) + 1)
    ]
    assert cuts == sorted(cuts)
    assert _chat(text, range(1, len(text) + 1)) == text


def test_hostile_openers_are_scanned_in_linear_time():
    text = ("<|tool" + " " * 7) * 9 + "<!"
    start = time.perf_counter()
    assert _pending_mention_cut(text, NAMES) == -1
    assert time.perf_counter() - start < 1
