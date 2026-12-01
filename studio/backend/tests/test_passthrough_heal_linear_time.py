# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool-call healing stays linear on adversarial replies: 1 MB inputs must finish far inside a bound a
quadratic scan or a backtracking regex would blow by orders of magnitude."""

from __future__ import annotations

import random
import re
import sys
import time
from pathlib import Path

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

import core.inference.passthrough_healing as ph  # noqa: E402
from core.tool_healing import _MISTRAL_BRACKET_RE, strip_trailing_close  # noqa: E402
from core.inference.passthrough_healing import (  # noqa: E402
    StreamToolCallHealer,
    heal_gate,
    heal_openai_message,
    native_tool_format,
)

XML_TEMPLATE = (
    "<tool_call>\n<function=x>\n<parameter=y>\nv\n</parameter>\n</function>\n</tool_call>"
)


def _tool(name, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = [
    _tool("bash", {"command": {"type": "string"}, "timeout": {"type": "integer"}}, ["command"]),
    _tool("fetch", {"method": {"type": "string"}, "url": {"type": "string"}}, ["method", "url"]),
]
VALID = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
GARBLED = "<tool_call>\n<function=bash>\n<bash>\nls\n</parameter>\n</function>\n</tool_call>\n"
CALL_HEAD = "<tool_call>\n<function=bash>\n"
CALL_TAIL = "\n</parameter>\n</function>\n</tool_call>"


def _rep(unit: str, size: int) -> str:
    return unit * max(1, size // len(unit))


# Each builds a reply of about ``size`` characters.
SHAPES = {
    "lt": lambda n: "<" * n,
    "param_prefix": lambda n: CALL_HEAD + _rep("<parameter", n),
    "param_opener": lambda n: CALL_HEAD + _rep("<parameter=", n) + CALL_TAIL,
    "param_openers_named": lambda n: CALL_HEAD + _rep("<parameter=command>\n", n) + CALL_TAIL,
    "lt_eq": lambda n: CALL_HEAD + _rep("<=", n) + CALL_TAIL,
    "header_spaces": lambda n: "<tool_call>\n<function=bash" + " " * n + CALL_TAIL,
    "value_blank_lines": lambda n: CALL_HEAD + _rep(" \n", n) + "ls" + CALL_TAIL,
    "value_spaces_closed": lambda n: VALID.replace("ls", "ls" + _rep(" \n", n)),
    "value_inner_spaces": lambda n: VALID.replace("ls", "ls" + _rep(" \n", n) + "x"),
    "value_inner_spaces_garbled": lambda n: GARBLED.replace("ls", "ls" + _rep(" \n", n) + "x"),
    "open_param_func_close": lambda n: CALL_HEAD
    + "<parameter=command>\nls"
    + _rep(" \n", n)
    + "x</function>",
    "value_spaces_garbled": lambda n: GARBLED.replace("ls", "ls" + _rep(" \n", n)),
    "func_close_spaces": lambda n: CALL_HEAD
    + '{"command": "ls"}'
    + _rep(" \n", n)
    + "x </function>",
    "unclosed_value": lambda n: CALL_HEAD + "<bash>\n" + "x" * n,
    "long_word_opener": lambda n: CALL_HEAD + "a" * n + ">\nls" + CALL_TAIL,
    "long_name": lambda n: "<tool_call>\n<function=" + "b" * n + ">\n<bash>\nls" + CALL_TAIL,
    "wraps": lambda n: _rep("<tool_call>", n),
    "wraps_spaced": lambda n: _rep("<tool_call>  \n ", n),
    "func_headers": lambda n: _rep("<function=bash>\n", n),
    "func_headers_garbled": lambda n: _rep("<tool_call>\n<function=bash>\n<bash>\n", n),
    "closers": lambda n: CALL_HEAD + "<bash>\nls\n" + _rep("</parameter>\n</function>\n", n),
    "func_closers": lambda n: _rep("</function>", n),
    "valid_calls": lambda n: _rep(VALID, n),
    "garbled_calls": lambda n: _rep(GARBLED, n),
    "json_openers": lambda n: _rep("<tool_call>{", n),
    "json_calls_unclosed": lambda n: _rep('<tool_call>{"name": "bash", "arguments": {}}', n),
    "mistral": lambda n: _rep("[TOOL_CALLS]bash{", n),
    "rehearsal": lambda n: _rep("x[ARGS]{", n),
    "bare_json_values": lambda n: _rep("{} ", n) + VALID,
    "bare_arrays": lambda n: _rep("[] ", n) + VALID,
    "bare_python_calls": lambda n: _rep('{"name": "python", "arguments": {"code": "1"}} ', n)
    + VALID,
    "bare_python_keys": lambda n: '{"name": "python", ' + _rep('"k": 1, ', n) + VALID,
    "bare_python_open_string": lambda n: '{"name": "python", "arguments": {"code": "'
    + "x" * n
    + VALID,
    "json_open_string": lambda n: '<tool_call>{"name": "bash", "arguments": {"command": "'
    + "x" * n,
    "json_nested": lambda n: "<tool_call>\n" + "{" * n,
    "mistral_nested": lambda n: "[TOOL_CALLS]" + "[" * n,
    "gemma_openers": lambda n: _rep("<|tool_call>call:bash{", n),
    "gemma_bare": lambda n: _rep("call:python{", n) + VALID,
    "inkling_openers": lambda n: _rep("<|content_invoke_tool_json|>{", n),
    "backslashes": lambda n: "\\" * n + VALID,
    "backticks": lambda n: "`" * n + VALID,
    "fences": lambda n: _rep("```\n", n) + VALID,
    "think_closers": lambda n: _rep("</think>[THINK]", n) + VALID,
    "nested_func_headers": lambda n: CALL_HEAD
    + "<parameter=command>\n"
    + _rep("<function=bash>\n", n)
    + CALL_TAIL,
    "think": lambda n: _rep("<think>", n) + VALID,
    "mentions": lambda n: _rep("`<function=bash>` ", n) + VALID,
    "prose": lambda n: _rep("The fox jumps over the lazy dog (x < y && y > z). ", n),
}
SIZE = 1 << 20
# A quadratic or backtracking path takes minutes at 1 MB; the slowest linear shape takes about 3 s.
BOUND_S = 10.0
# Token-sized deltas, as servers stream; one delta carrying many calls reparses the rest per call.
DELTA = 64


def _allowed():
    return heal_gate(None, TOOLS, chat_template = XML_TEMPLATE)


def _timed(fn) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


@pytest.mark.parametrize("allow_incomplete", [True, False])
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_message_heal_is_linear(shape, allow_incomplete):
    text = SHAPES[shape](SIZE)
    allowed = _allowed()
    elapsed = _timed(
        lambda: heal_openai_message({"content": text}, allowed, TOOLS, allow_incomplete)
    )
    assert elapsed < BOUND_S, f"{shape}: {elapsed:.2f}s"


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_stream_heal_is_linear(shape):
    text = SHAPES[shape](SIZE)

    def run():
        healer = StreamToolCallHealer(_allowed(), TOOLS)
        out = []
        for start in range(0, len(text), DELTA):
            out.extend(healer.feed(text[start : start + DELTA]))
        out.extend(healer.finalize())
        return out

    assert _timed(run) < BOUND_S, shape


@pytest.mark.parametrize(
    "prefix",
    [
        # A closed call waiting for its wrapper close, then a long reply: each delta used to reparse the buffer.
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n",
        "<tool_call>\n<function=bash>\n<bash>\nls\n</parameter>\n</function>\n",
        "[TOOL_CALLS]</function>",
    ],
)
def test_small_deltas_do_not_rescan_the_held_buffer(prefix):
    tail = _rep("The fox jumps over the lazy dog, again and again. ", 60_000)

    def run():
        healer = StreamToolCallHealer(_allowed(), TOOLS)
        out = []
        for start in range(0, len(prefix), 4):
            out.extend(healer.feed(prefix[start : start + 4]))
        for start in range(0, len(tail), 4):
            out.extend(healer.feed(tail[start : start + 4]))
        out.extend(healer.finalize())
        return out

    assert _timed(run) < BOUND_S


def test_native_format_relay_is_linear():
    # Prose relayed before a native opener used to be re-copied whole on every delta.
    text = _rep("The fox jumps over the lazy dog. ", SIZE) + "<minimax:tool_call>"

    def run():
        healer = StreamToolCallHealer(
            _allowed(), TOOLS, native = native_tool_format("<minimax:tool_call>")
        )
        for start in range(0, len(text), 4):
            healer.feed(text[start : start + 4])
        return healer.finalize()

    assert _timed(run) < BOUND_S


def test_a_waiting_buffer_is_not_reparsed_per_prose_delta(monkeypatch):
    calls = []
    inner = ph.parse_tool_calls_from_text

    def counting(content, **kwargs):
        calls.append(len(content))
        return inner(content, **kwargs)

    monkeypatch.setattr(ph, "parse_tool_calls_from_text", counting)
    healer = StreamToolCallHealer(_allowed(), TOOLS)
    # A closed call inside a still-open wrapper waits for </tool_call>.
    assert healer.feed(VALID.replace("</tool_call>\n", "")) == []
    waited = len(calls)
    for _ in range(500):
        assert healer.feed("more words ") == []
    assert len(calls) == waited
    events = healer.feed("</tool_call>") + healer.finalize()
    assert len(calls) == waited + 1
    assert [kind for kind, _ in events].count("tool_call") == 1
    assert "more words " * 500 in "".join(value for kind, value in events if kind == "text")


def test_mistral_head_is_the_bracket_regex_without_its_lookahead():
    # The strict gate settles a tag once its match cannot change; that bound reads this split.
    assert ph._MISTRAL_HEAD_RE.pattern + r"(?=\{)" == _MISTRAL_BRACKET_RE.pattern


@pytest.mark.parametrize(
    "tags", [("</parameter>",), ("</parameter>", "</param>"), ("</function>",)]
)
def test_strip_trailing_close_matches_the_regex_it_replaces(tags):
    pattern = re.compile(r"\s*(?:" + "|".join(map(re.escape, tags)) + r")\s*$")
    pieces = ["a", " ", "\n", "\t", "\u2003", "\x1c", *tags, "</param", "x</parameter>y"]
    rng = random.Random(3407)
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 12)))
        assert strip_trailing_close(text, tags) == pattern.sub("", text), repr(text)
