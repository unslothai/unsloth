# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Auto-Heal dropped trailing newlines strict mode kept; write_file lost the final newline."""

from __future__ import annotations

import json

import pytest

from core import tool_healing
from core.inference.tool_call_parser import parse_tool_calls_from_text

CONTENT = "def f():\n    return 1\n"


def _args(
    text,
    allow_incomplete,
    parser = parse_tool_calls_from_text,
):
    calls = parser(text, allow_incomplete = allow_incomplete)
    assert len(calls) == 1
    return json.loads(calls[0]["function"]["arguments"])


def _qwen(params):
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function=write_file>\n{body}</function>\n</tool_call>"


def _attr(params):
    body = "".join(f'<parameter name="{k}">\n{v}\n</parameter>\n' for k, v in params.items())
    return f'<function name="write_file">\n{body}</function>'


@pytest.mark.parametrize("allow_incomplete", [True, False])
@pytest.mark.parametrize("render", [_qwen, _attr])
@pytest.mark.parametrize(
    "params",
    [
        {"content": CONTENT},
        {"path": "f.py", "content": CONTENT},
        {"content": CONTENT, "path": "f.py"},
        {"content": "a\n\n\n"},
        {"content": "\n"},
    ],
)
def test_trailing_newlines_survive(render, params, allow_incomplete):
    assert _args(render(params), allow_incomplete) == params


@pytest.mark.parametrize("allow_incomplete", [True, False])
def test_healer_matches_strict(allow_incomplete):
    params = {"path": "f.py", "content": CONTENT}
    text = _qwen(params)
    assert _args(text, allow_incomplete, tool_healing.parse_tool_calls_from_text) == params


@pytest.mark.parametrize("allow_incomplete", [True, False])
@pytest.mark.parametrize(
    "text",
    [
        "<function=write_file>\r\n<parameter=content>\r\nx\r\n</parameter>\r\n</function>",
        '<function name="write_file">\r\n<parameter name="content">\r\nx\r\n</parameter>\r\n</function>',
    ],
)
def test_crlf_wrapping_newline_trimmed(text, allow_incomplete):
    assert _args(text, allow_incomplete) == {"content": "x"}


def test_inline_padding_before_close_still_trimmed():
    text = "<function=web_search>\n<parameter=query>mars </parameter>\n</function>"
    assert _args(text, True) == {"query": "mars"}


@pytest.mark.parametrize(
    "parser", [parse_tool_calls_from_text, tool_healing.parse_tool_calls_from_text]
)
def test_space_only_line_before_close_stays_linear(parser):
    import time

    text = (
        "<function=write_file>\n<parameter=content>\nx\n"
        + " " * 64000
        + "\n</parameter>\n</function>"
    )
    start = time.perf_counter()
    assert _args(text, True, parser) == {"content": "x\n" + " " * 64000}
    assert time.perf_counter() - start < 2
