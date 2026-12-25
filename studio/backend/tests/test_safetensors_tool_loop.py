# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Safetensors tool-call parsing and loop state, run against fake generators with no model load."""

import copy
import json
import threading
from typing import cast

import pytest

from core.inference import safetensors_agentic
from core.inference import tool_call_parser
from core.inference.safetensors_agentic import (
    _coerce_arguments,
    _detect_render_html_tool_start,
    run_safetensors_tool_loop,
    strip_tool_markup_streaming,
)
from core.inference.tool_call_parser import (
    BUDGET_EXHAUSTED_NUDGE,
    NUDGE_TOOL_CALLS_STATUS,
    has_tool_signal,
    parse_tool_calls_from_text,
    strip_tool_markup,
)
from state import tool_approvals
from state.tool_approvals import resolve_tool_decision
from utils.datasets import is_gpt_oss_model_name


def _shared_setup_1():
    exec_fn = FakeExecuteTool(["Rendered HTML canvas."])
    turn_iter = iter(
        [
            [
                "<function=render_html>",
                "<parameter=code><!doctype html><html>",
                "<body>Hi</body></html></parameter></function>",
            ],
            ["Done."],
        ]
    )
    return exec_fn, turn_iter


def _shared_setup_2():
    from types import SimpleNamespace

    from core.inference.chat_template_helpers import render_with_native_template_fallback

    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "web_search"}}]
    return SimpleNamespace, messages, render_with_native_template_fallback, tools


def _shared_setup_3(_gen, exec_fn):
    loop = run_safetensors_tool_loop(
        single_turn = _gen,
        messages = [{"role": "user", "content": "make html"}],
        tools = [{"type": "function", "function": {"name": "render_html"}}],
        execute_tool = exec_fn,
    )
    return loop


def _shared_setup_4(exec_fn, loop):
    events = _collect_events(loop)

    assert exec_fn.calls == [("web_search", {"query": "cats"})]
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert contents[-1] == "Here is the answer."


def _shared_setup_5(exec_fn, loop):
    events = _collect_events(loop)
    assert exec_fn.calls == []
    texts = [e["text"] for e in events if e["type"] == "content"]
    assert any("I'll search the web for that." in t for t in texts)
    assert not any("SHOULD NOT APPEAR" in t for t in texts)


def _shared_setup_6(args, name, text):
    result = parse_tool_calls_from_text(text)
    assert len(result) == 1
    assert result[0]["function"]["name"] == name
    assert json.loads(result[0]["function"]["arguments"]) == args


def _shared_setup_7(exec_fn):
    assert exec_fn.calls == [("web_search", {"query": "x"}), ("python", {"code": "print(1)"})]


class TestParser:
    def test_json_tool_call(self):
        text = '<tool_call>{"name":"web_search","arguments":{"query":"hello"}}</tool_call>'
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        tc = result[0]
        assert tc["type"] == "function"
        assert tc["function"]["name"] == "web_search"
        assert isinstance(tc["function"]["arguments"], str)
        assert "hello" in tc["function"]["arguments"]

    def test_json_tool_call_unclosed_requires_healing(self):
        text = '<tool_call>{"name":"python","arguments":{"code":"print(1)"}}'
        assert parse_tool_calls_from_text(text)[0]["function"]["name"] == "python"
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []

    def test_xml_unclosed_requires_healing(self):
        text = "<function=terminal><parameter=command>ls -la"
        assert parse_tool_calls_from_text(text)[0]["function"]["name"] == "terminal"
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []

    @pytest.mark.parametrize(
        "text, name, args",
        [
            pytest.param(
                '<|tool_call>call:terminal{command:"ls -la",workdir:"."}<tool_call|>',
                "terminal",
                {"command": "ls -la", "workdir": "."},
                id = "gemma_native_tool_call",
            ),
            pytest.param(
                '<|tool_call>call:web_search{query:<|"|>openai news<|"|>}<tool_call|>',
                "web_search",
                {"query": "openai news"},
                id = "gemma_native_tool_call_template_quotes",
            ),
            pytest.param(
                r'<|tool_call>call:ls{path:<|"|>C:\Users\wasim\repo<|"|>}<tool_call|>',
                "ls",
                {"path": r"C:\Users\wasim\repo"},
                id = "gemma_native_tool_call_template_quotes_escape_backslashes",
            ),
            pytest.param(
                '<|tool_call>call:mcp__srv__create-issue{issue-title:"Bug report"}<tool_call|>',
                "mcp__srv__create-issue",
                {"issue-title": "Bug report"},
                id = "gemma_native_tool_call_hyphenated_argument_name",
            ),
            pytest.param(
                '<|tool_call>call:terminal{command:"echo {foo:bar}"}<tool_call|>',
                "terminal",
                {"command": "echo {foo:bar}"},
                id = "gemma_native_tool_call_keeps_braces_inside_string_value",
            ),
            pytest.param(
                "<|tool_call>call:get_weather{location:Tokyo,unit:celsius}<tool_call|>",
                "get_weather",
                {"location": "Tokyo", "unit": "celsius"},
                id = "gemma_native_tool_call_bare_string_values",
            ),
            pytest.param(
                "<function=python><parameter=code>\n    indented = 1\n    more\n</parameter></function>",
                "python",
                {"code": "    indented = 1\n    more"},
                id = "xml_param_preserves_leading_indentation",
            ),
            pytest.param(
                '[TOOL_CALLS]search{"q":"explain [THINK] blocks"}',
                "search",
                {"q": "explain [THINK] blocks"},
                id = "bracket_tag_argument_with_think_literal_is_preserved",
            ),
            pytest.param(
                '<think>plan: search[ARGS]{"q":"x"}</think>search[ARGS]{"q":"real"}',
                "search",
                {"q": "real"},
                id = "real_call_after_think_with_rehearsal_inside",
            ),
            pytest.param(
                '<tool_call>{"name":"write","arguments":{"text":"compare <think> and </think> tags"}}</tool_call>',
                "write",
                {"text": "compare <think> and </think> tags"},
                id = "think_literal_inside_real_tool_argument_is_preserved",
            ),
        ],
    )
    def test_call_parses_to_name_and_args(self, text, name, args):
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == name
        assert isinstance(result[0]["function"]["arguments"], str)
        assert json.loads(result[0]["function"]["arguments"]) == args

    @pytest.mark.parametrize(
        "text, name, fragment",
        [
            pytest.param(
                "<function=python><parameter=code>print('hi')</parameter></function>",
                "python",
                "print('hi')",
                id = "xml_function_call",
            ),
            pytest.param(
                "<function=terminal><parameter=command>ls -la",
                "terminal",
                "ls -la",
                id = "xml_unclosed",
            ),
            pytest.param(
                "<function=python><parameter=code>html = '<a></a>'\nprint('hi')</parameter></function>",
                "python",
                "print('hi')",
                id = "code_with_embedded_xml",
            ),
            pytest.param(
                "<function=python><parameter=code>print('<function=render_html>')</parameter></function>",
                "python",
                "<function=render_html>",
                id = "function_signal_inside_parameter_is_literal",
            ),
            pytest.param(
                '[TOOL_CALLS]web_search{"query":"weather"}',
                "web_search",
                "weather",
                id = "mistral_bracket_basic",
            ),
            pytest.param(
                '[TOOL_CALLS]python  \n  {"code":"print(1)"}',
                "python",
                "print(1)",
                id = "mistral_bracket_with_whitespace",
            ),
            pytest.param(
                'web_search[ARGS]{"code":"print(1)"}',
                "web_search",
                "print(1)",
                id = "rehearsal_basic",
            ),
        ],
    )
    def test_call_parses_to_name_and_argument_fragment(self, text, name, fragment):
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == name
        assert isinstance(result[0]["function"]["arguments"], str)
        assert fragment in result[0]["function"]["arguments"]

    @pytest.mark.parametrize(
        "text, name",
        [
            pytest.param(
                '<tool_call>{"name":"python","arguments":{"code":"print(1)"}}',
                "python",
                id = "json_tool_call_unclosed",
            ),
            pytest.param(
                'Sure, I will look that up.\n[TOOL_CALLS]web_search{"query":"weather"}\nCalling now.',
                "web_search",
                id = "mistral_bracket_with_prose",
            ),
            pytest.param(
                '[TOOL_CALLS]web_search{"opts":[1,2,3]}',
                "web_search",
                id = "mistral_bracket_object_with_array_value",
            ),
            pytest.param(
                'I should call the web_search tool. Like this: web_search[ARGS]{"code":"x = 1"}',
                "web_search",
                id = "rehearsal_with_prose",
            ),
            pytest.param(
                '[TOOL_CALLS]mcp__srv__list-issues{"q":"x"}',
                "mcp__srv__list-issues",
                id = "mistral_bracket_hyphenated_mcp_name",
            ),
            pytest.param(
                '[TOOL_CALLS]mcp__srv__list-issues[ARGS]{"q":"x"}',
                "mcp__srv__list-issues",
                id = "rehearsal_hyphenated_mcp_name",
            ),
            pytest.param(
                '<think>planning</think>web_search[ARGS]{"code":"print(1)"}',
                "web_search",
                id = "rehearsal_after_closed_think_still_parsed",
            ),
            pytest.param(
                'planning web_search[ARGS]{"query":"draft"}</think>'
                'get_weather[ARGS]{"code":"print(1)"}',
                "get_weather",
                id = "rehearsal_inside_prefilled_think_is_ignored",
            ),
            pytest.param(
                'web_search[ARGS]{"query":"what is </think>"}',
                "web_search",
                id = "literal_close_think_in_leading_argument_not_prefill",
            ),
            pytest.param(
                'Now web_search[ARGS]{"query":"x"}</think> answer',
                "web_search",
                id = "stray_close_after_real_call_not_treated_as_prefill",
            ),
            pytest.param(
                "<think>I will use web_search to find the weather.</think>"
                '<tool_call>{"name":"web_search","arguments":{"query":"sf"}}</tool_call>',
                "web_search",
                id = "think_block_stripped_before_xml",
            ),
            pytest.param(
                '<think>Let me search for that.</think>\n[TOOL_CALLS]web_search{"query":"weather"}',
                "web_search",
                id = "think_block_stripped_before_bracket_tag",
            ),
            pytest.param(
                '[THINK]planning my next call[/THINK][TOOL_CALLS]python{"code":"print(1)"}',
                "python",
                id = "uppercase_think_tag_stripped",
            ),
            pytest.param(
                '<tool_call>{"name":"primary","arguments":{}}</tool_call>[TOOL_CALLS]secondary{"k":"v"}',
                "primary",
                id = "xml_wins_over_bracket",
            ),
        ],
    )
    def test_call_parses_to_single_named_call(self, text, name):
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == name

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("<tool_call>{not valid json}</tool_call>", id = "bad_json_does_not_raise"),
            pytest.param(
                "[TOOL_CALLS]web_search{not valid}", id = "mistral_bracket_bad_json_dropped"
            ),
            pytest.param("python[ARGS]{not valid json}", id = "rehearsal_bad_json_dropped"),
            pytest.param(
                '<think>I should call web_search[ARGS]{"query":"weather"} next to find the answer.',
                id = "rehearsal_inside_unclosed_think_is_ignored",
            ),
            pytest.param(
                '[THINK]planning to use python[ARGS]{"code":"print(1)"} but not yet.',
                id = "rehearsal_inside_unclosed_bracket_think_is_ignored",
            ),
            pytest.param(
                '<think>I might call <tool_call>{"name":"web_search","arguments":{}}</tool_call> '
                "but I am not sure</think>\nLet me just answer directly.",
                id = "think_block_hides_inner_tool_call",
            ),
        ],
    )
    def test_text_yields_no_tool_calls(self, text):
        assert parse_tool_calls_from_text(text) == []

    def test_multiple_calls(self):
        text = (
            '<tool_call>{"name":"web_search","arguments":{"query":"a"}}</tool_call>'
            '<tool_call>{"name":"web_search","arguments":{"query":"b"}}</tool_call>'
        )
        result = parse_tool_calls_from_text(text)
        assert len(result) == 2
        assert result[0]["function"]["name"] == "web_search"
        assert result[1]["function"]["name"] == "web_search"

    def test_has_tool_signal(self):
        assert has_tool_signal("blah <tool_call> x")
        assert has_tool_signal("blah <|tool_call>call:terminal")
        assert has_tool_signal("hi <function=foo>...")
        assert has_tool_signal("ok [TOOL_CALLS]web_search{...")
        assert has_tool_signal("fine python[ARGS]{...")
        assert not has_tool_signal("hello world")

    def test_render_html_start_detector_uses_first_tool(self):
        assert _detect_render_html_tool_start("<function=render_html>")
        assert _detect_render_html_tool_start(
            '<tool_call>{"name":"render_html","arguments":{"code":"<html>"}'
        )
        assert not _detect_render_html_tool_start(
            "<function=python><parameter=code>'<function=render_html>'"
        )
        assert not _detect_render_html_tool_start(
            '<tool_call>{"name":"python","arguments":{"code":"<function=render_html>"}}'
        )

    def test_render_html_start_detector_covers_mistral_and_rehearsal_forms(self):
        assert _detect_render_html_tool_start('[TOOL_CALLS]render_html{"code":"<html>"}')
        assert _detect_render_html_tool_start('[TOOL_CALLS]render_html[ARGS]{"code":"x"}')
        assert _detect_render_html_tool_start(
            '[TOOL_CALLS] [{"name":"render_html","arguments":{}}]'
        )
        assert _detect_render_html_tool_start('render_html[ARGS]{"code":"<html>"}')
        assert not _detect_render_html_tool_start('[TOOL_CALLS]web_search{"q":"x"}')
        assert not _detect_render_html_tool_start('web_search[ARGS]{"q":"x"}')
        assert not _detect_render_html_tool_start('python[ARGS]{"code":"render_html[ARGS]{}"}')
        assert not _detect_render_html_tool_start("use render_html[ARGS] to render")

    def test_render_html_start_detector_skips_think_block_rehearsal(self):
        assert not _detect_render_html_tool_start(
            '<think>draft render_html[ARGS]{"code":"x"}</think>python[ARGS]{"code":"print(1)"}'
        )
        assert not _detect_render_html_tool_start(
            '[THINK]render_html[ARGS]{"code":"x"}[/THINK]web_search[ARGS]{"q":"y"}'
        )
        assert _detect_render_html_tool_start(
            '<think>web_search[ARGS]{"q":"x"}</think>render_html[ARGS]{"code":"<html>"}'
        )
        assert not _detect_render_html_tool_start('<think>render_html[ARGS]{"code":"x"}</think>')

    def test_render_html_start_detector_reads_top_level_array_name(self):
        assert not _detect_render_html_tool_start(
            '[TOOL_CALLS] [{"arguments":{"name":"render_html"},"name":"python"}]'
        )
        assert _detect_render_html_tool_start(
            '[TOOL_CALLS] [{"arguments":{"name":"python"},"name":"render_html"}]'
        )

    def test_strip_markup_closed(self):
        text = "before <tool_call>{}</tool_call> after"
        assert strip_tool_markup(text) == "before  after"
        text = 'before <|tool_call>call:terminal{command:"ls"}<tool_call|> after'
        assert strip_tool_markup(text) == "before  after"

    def test_strip_named_mistral_call_consumes_trailing_eos(self):
        text = '[TOOL_CALLS]web_search{"query":"cats"}</s>'
        assert strip_tool_markup(text) == ""
        text = '[TOOL_CALLS]web_search{"query":"cats"}</s> and then'
        assert strip_tool_markup(text) == " and then"

    def test_strip_markup_unclosed_final(self):
        text = "before <tool_call>{partial"
        assert strip_tool_markup(text, final = True) == "before"
        assert "partial" in strip_tool_markup(text)
        assert strip_tool_markup("before <|tool_call>call:terminal{", final = True) == "before"

    def test_streaming_strip_respects_disabled_healing(self):
        raw = 'before <tool_call>{"name":"web_search"'
        assert strip_tool_markup_streaming(raw, auto_heal_tool_calls = False) == raw
        assert strip_tool_markup_streaming(raw) == "before "

    def test_streaming_strip_respects_disabled_healing_without_tool_protocol(self):
        raw = 'before <tool_call>{"name":"web_search"'
        assert strip_tool_markup_streaming(raw, auto_heal_tool_calls = False) == raw
        assert (
            strip_tool_markup_streaming(
                raw,
                auto_heal_tool_calls = False,
                tool_protocol_active = True,
            )
            == "before "
        )

    def test_mistral_bracket_nested_json(self):
        text = '[TOOL_CALLS]web_search{"query":"a {nested} brace","opts":{"limit":5}}'
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        import json as _json

        args = _json.loads(result[0]["function"]["arguments"])
        assert args["query"] == "a {nested} brace"
        assert args["opts"] == {"limit": 5}

    def test_streaming_strip_removes_partial_bracket_marker(self):
        assert strip_tool_markup("answer [TOOL_CALLS]web_search", final = True) == "answer"
        assert strip_tool_markup("text get_weather[ARGS]", final = True) == "text"
        partial = "answer [TOOL_CALLS]web_search"
        assert strip_tool_markup(partial, final = False) == partial

    def test_strip_removes_two_level_nested_bracket_call_keeps_prose(self):
        text = 'before [TOOL_CALLS]search{"f":{"g":{"h":1}}} after'
        assert strip_tool_markup(text, final = False) == "before  after"
        assert strip_tool_markup(text, final = True) == "before  after"

    def test_strip_removes_call_with_literal_think_in_argument(self):
        text = (
            '<tool_call>{"name":"write","arguments":'
            '{"text":"compare <think> and </think> tags"}}</tool_call>'
        )
        assert strip_tool_markup(text, final = True) == ""

    def test_strip_preserves_real_think_but_strips_call_with_literal_think(self):
        text = (
            "<think>planning</think> ok "
            '<tool_call>{"name":"w","arguments":{"t":"<think>x</think>"}}</tool_call> done'
        )
        out = strip_tool_markup(text, final = True)
        assert "<think>planning</think>" in out
        assert "<tool_call>" not in out and '"name"' not in out
        assert "ok" in out and "done" in out

    def test_prose_mentioning_args_marker_is_not_truncated(self):
        text = "Please pass foo[ARGS] to the template and continue reading."
        assert strip_tool_markup(text, final = True) == text

    def test_streaming_strip_handles_mistral_v11_call_id_args(self):
        raw = 'before [TOOL_CALLS]web_search[CALL_ID]abc123[ARGS]{"q":"x"} after'
        out = strip_tool_markup_streaming(raw)
        assert "[TOOL_CALLS]" not in out and "[CALL_ID]" not in out and "[ARGS]" not in out
        assert "before" in out and "after" in out

    def test_strip_bracket_tag_closed(self):
        text = 'before [TOOL_CALLS]web_search{"q":"hi"} after'
        assert "[TOOL_CALLS]" not in strip_tool_markup(text)
        assert "before" in strip_tool_markup(text)
        assert "after" in strip_tool_markup(text)

    def test_strip_rehearsal_closed(self):
        text = 'prose web_search[ARGS]{"code":"x"} more prose'
        cleaned = strip_tool_markup(text)
        assert "[ARGS]" not in cleaned
        assert "prose" in cleaned
        assert "more prose" in cleaned

    def test_strip_bracket_tag_unclosed_final(self):
        text = 'before [TOOL_CALLS]web_search{"q":"part'
        cleaned = strip_tool_markup(text, final = True)
        assert "TOOL_CALLS" not in cleaned
        assert cleaned == "before"

    def test_mistral_canonical_array_is_parsed(self):
        text = '[TOOL_CALLS] [{"name":"a","arguments":{"x":1}},{"name":"b","arguments":{"y":2}}]'
        result = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in result] == ["a", "b"]
        assert json.loads(result[0]["function"]["arguments"]) == {"x": 1}
        assert json.loads(result[1]["function"]["arguments"]) == {"y": 2}

    def test_mistral_array_string_arguments_are_decoded(self):
        text = '[TOOL_CALLS] [{"name":"a","arguments":"{\\"x\\":1}"}]'
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert json.loads(result[0]["function"]["arguments"]) == {"x": 1}

    def test_mistral_array_scalar_string_argument_not_double_encoded(self):
        array = parse_tool_calls_from_text(
            '[TOOL_CALLS][{"name":"web_search","arguments":"weather"}]'
        )
        xml = parse_tool_calls_from_text(
            '<tool_call>{"name":"web_search","arguments":"weather"}</tool_call>'
        )
        assert array[0]["function"]["arguments"] == xml[0]["function"]["arguments"] == "weather"
        healed = _coerce_arguments(
            array[0]["function"]["arguments"], heal = True, tool_name = "web_search"
        )
        assert healed == {"query": "weather"}

    def test_mistral_array_strip_keeps_trailing_prose(self):
        text = 'answer [TOOL_CALLS] [{"name":"a","arguments":{}}] tail'
        assert strip_tool_markup(text, final = True) == "answer  tail"

    def test_mistral_and_rehearsal_in_one_message_both_parse(self):
        text = '[TOOL_CALLS]a{"x":1} then b[ARGS]{"y":2}'
        result = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in result] == ["a", "b"]

    def test_mistral_v11_call_id_is_not_the_function_name(self):
        result = parse_tool_calls_from_text('[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{"q":"x"}')
        assert len(result) == 1
        assert result[0]["function"]["name"] == "get_weather"
        assert json.loads(result[0]["function"]["arguments"]) == {"q": "x"}
        r2 = parse_tool_calls_from_text('[TOOL_CALLS]get_weather[ARGS]{"q":"y"}')
        assert r2[0]["function"]["name"] == "get_weather"

    def test_strip_preserves_rehearsal_inside_think(self):
        text = '<think>plan: search[ARGS]{"q":"x"}</think> A'
        out = strip_tool_markup(text, final = True)
        assert out == text
        assert "search[ARGS]" in out

    def test_streaming_strip_preserves_rehearsal_inside_think(self):
        text = '<think>plan: search[ARGS]{"q":"x"}</think> A'
        assert strip_tool_markup_streaming(text) == text
        assert strip_tool_markup_streaming(text, tool_protocol_active = True) == text
        partial = '<think>plan: search[ARGS]{"q":"x"}'
        assert strip_tool_markup_streaming(partial, tool_protocol_active = True) == partial

    def test_streaming_strip_still_removes_real_call_outside_think(self):
        text = '<think>reason</think> web_search[ARGS]{"q":"x"}'
        out = strip_tool_markup_streaming(text, tool_protocol_active = True)
        assert "web_search[ARGS]" not in out
        assert "<think>reason</think>" in out

    def test_strip_bracket_calls_is_linear(self):
        import time

        text = '[TOOL_CALLS]f{"a":1}' * 4000
        t0 = time.perf_counter()
        out = strip_tool_markup(text, final = True)
        elapsed = time.perf_counter() - t0
        assert "[TOOL_CALLS]" not in out
        assert elapsed < 1.0, f"strip took {elapsed * 1000:.0f}ms on 4000 bracket calls"

    def test_streaming_strip_handles_nested_mistral_json(self):
        raw = 'ok [TOOL_CALLS]foo{"a":{"b":1}} tail'
        out = strip_tool_markup_streaming(raw)
        assert "[TOOL_CALLS]" not in out
        assert "}" not in out
        assert "ok " in out and "tail" in out

    def test_streaming_strip_handles_nested_wrapperless_gemma(self):
        raw = "ok\ncall:f{loc:{city:NYC},n:3} tail"
        out = strip_tool_markup_streaming(raw)
        assert "call:f" not in out
        assert "}" not in out
        assert "ok" in out and "tail" in out
        inline = "ok call:f{loc:{city:NYC},n:3} tail"
        assert strip_tool_markup_streaming(inline) == inline

    def test_streaming_strip_keeps_prose_after_function_xml_with_literal_marker(self):
        raw = (
            "pref <function=python><parameter=code>"
            'print("<function=x>")</parameter></function> tail'
        )
        assert strip_tool_markup_streaming(raw) == "pref  tail"
        assert strip_tool_markup_streaming(raw) == strip_tool_markup(raw, final = True)

    def test_streaming_strip_drops_leading_magistral_reasoning(self):
        closed = "[THINK]Let me think. 2+2 is 4.[/THINK]The answer is 4."
        assert strip_tool_markup_streaming(closed) == "The answer is 4."
        assert strip_tool_markup_streaming(closed) == strip_tool_markup(closed, final = True)
        assert strip_tool_markup_streaming("[THINK]still thinking") == ""
        assert strip_tool_markup_streaming("[THINK]r[/THINK]The") == "The"
        assert strip_tool_markup_streaming("[THINK]r[/THINK]The answer") == "The answer"
        assert strip_tool_markup_streaming("hi [THINK] later") == "hi [THINK] later"


class TestParserMultiFormat:
    """Shared-parser coverage: every family's emission maps to the same OpenAI shape."""

    @pytest.mark.parametrize(
        "text, name, args",
        [
            pytest.param(
                '<|python_tag|>brave_search.call(query="weather in Tokyo")',
                "brave_search",
                {"query": "weather in Tokyo"},
                id = "llama3_python_tag_dot_call",
            ),
            pytest.param(
                '<|python_tag|>get_weather.call(location="Tokyo", units="celsius", days=5)',
                "get_weather",
                {"location": "Tokyo", "units": "celsius", "days": 5},
                id = "llama3_python_tag_dot_call_multi_arg",
            ),
            pytest.param(
                '<|python_tag|>{"name":"web_search","parameters":{"query":"hi","n":5}}',
                "web_search",
                {"query": "hi", "n": 5},
                id = "llama3_python_tag_json_form",
            ),
            pytest.param(
                '<|python_tag|>{"name":"python","parameters":{"code":"print(2+2)"}}<|eom_id|>',
                "python",
                {"code": "print(2+2)"},
                id = "llama3_python_tag_json_form_with_eom",
            ),
            pytest.param(
                '{"name":"web_search","parameters":{"query":"Tokyo weather"}}',
                "web_search",
                {"query": "Tokyo weather"},
                id = "llama3_2_bare_json_parameters",
            ),
            pytest.param(
                '{"name":"add","arguments":{"a":1,"b":2}}',
                "add",
                {"a": 1, "b": 2},
                id = "llama3_2_bare_json_arguments_key",
            ),
            pytest.param(
                '[TOOL_CALLS] [{"name":"get_weather","parameters":{"city":"Paris"}}]',
                "get_weather",
                {"city": "Paris"},
                id = "mistral_array_parameters_key_alias",
            ),
            pytest.param(
                '[TOOL_CALLS]add{"a":3.5,"b":4}', "add", {"a": 3.5, "b": 4}, id = "mistral_v11_single"
            ),
            pytest.param(
                '[TOOL_CALLS]add[ARGS]{"a":1,"b":2}',
                "add",
                {"a": 1, "b": 2},
                id = "mistral_v11_with_args_marker",
            ),
            pytest.param(
                '[TOOL_CALLS]special_function[CALL_ID]123456789[ARGS]{"arg1": 1}',
                "special_function",
                {"arg1": 1},
                id = "mistral_call_id_form",
            ),
            pytest.param(
                '[THINK]Let me think about [TOOL_CALLS]fake[ARGS]{"x":1} '
                'and more[/THINK][TOOL_CALLS]real_fn[ARGS]{"y":2}',
                "real_fn",
                {"y": 2},
                id = "mistral_think_reasoning_ignored",
            ),
            pytest.param(
                '[TOOL_CALLS]search[ARGS]{"q":"explain the [THINK] token"}',
                "search",
                {"q": "explain the [THINK] token"},
                id = "mistral_think_literal_in_argument_preserved",
            ),
            pytest.param(
                '<|tool_call>call:get_weather{location:<|"|>Tokyo<|"|>,units:<|"|>celsius<|"|>}<tool_call|>',
                "get_weather",
                {"location": "Tokyo", "units": "celsius"},
                id = "gemma4_simple_call",
            ),
            pytest.param(
                "<|tool_call>call:set_pref{enabled:true,attempts:5,threshold:1.5,nickname:null}<tool_call|>",
                "set_pref",
                {"enabled": True, "attempts": 5, "threshold": 1.5, "nickname": None},
                id = "gemma4_with_primitives",
            ),
            pytest.param(
                '<|tool_call>call:search{query:<|"|>foo<|"|>,'
                'filters:{site:<|"|>example.com<|"|>,recent:true},tags:[<|"|>a<|"|>,<|"|>b<|"|>]}<tool_call|>',
                "search",
                {
                    "query": "foo",
                    "filters": {"site": "example.com", "recent": True},
                    "tags": ["a", "b"],
                },
                id = "gemma4_nested_args",
            ),
            pytest.param(
                "call:web_search{query:weather in San Francisco right now}",
                "web_search",
                {"query": "weather in San Francisco right now"},
                id = "gemma4_bare_stripped_call",
            ),
            pytest.param(
                "call:web_search{query:pytorch latest, url:https://pytorch.org}",
                "web_search",
                {"query": "pytorch latest", "url": "https://pytorch.org"},
                id = "gemma4_bare_multi_arg",
            ),
        ],
    )
    def test_family_call_parses_to_name_and_args(self, text, name, args):
        _shared_setup_6(args, name, text)

    @pytest.mark.parametrize(
        "text, names",
        [
            pytest.param(
                '{"name":"a","parameters":{}}; {"name":"b","parameters":{}}',
                ["a", "b"],
                id = "llama3_2_bare_json_multi_call",
            ),
            pytest.param(
                '[TOOL_CALLS] [{"name":"a","arguments":{"x":1},"id":"id1"},'
                '{"name":"b","arguments":{"y":2},"id":"id2"}]',
                ["a", "b"],
                id = "mistral_pre_v11_array_multi",
            ),
            pytest.param(
                '[TOOL_CALLS]add{"a":1}[TOOL_CALLS]sub{"b":2}',
                ["add", "sub"],
                id = "mistral_v11_parallel",
            ),
            pytest.param(
                '[TOOL_CALLS]special_function[CALL_ID]000000001[ARGS]{"arg1": 1}'
                '[TOOL_CALLS]special_function_with_opt[CALL_ID]000000002[ARGS]{"arg1": 1, "arg2": 2}',
                ["special_function", "special_function_with_opt"],
                id = "mistral_call_id_form_parallel",
            ),
            pytest.param(
                "<|tool_call>call:a{x:1}<tool_call|><|tool_call>call:b{y:2}<tool_call|>",
                ["a", "b"],
                id = "gemma4_multi_call",
            ),
        ],
    )
    def test_family_parallel_calls_parse_in_order(self, text, names):
        result = parse_tool_calls_from_text(text)
        assert len(result) == len(names)
        assert [c["function"]["name"] for c in result] == names

    @pytest.mark.parametrize(
        "text, name",
        [
            pytest.param(
                '{"name":"x","parameters":{"y":1}}<|eom_id|>',
                "x",
                id = "llama3_2_bare_json_with_eom_sentinel",
            ),
            pytest.param(
                '<|eot_id|>{"name":"x","parameters":{}}',
                "x",
                id = "llama3_2_bare_json_leading_sentinel_skipped",
            ),
            pytest.param(
                '[TOOL_CALLS] [{"name":"web_search","arguments":{"q":"x"},"id":"id"}',
                "web_search",
                id = "mistral_pre_v11_unclosed_array",
            ),
        ],
    )
    def test_family_call_parses_to_single_named_call(self, text, name):
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == name

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(
                "Hello world, how are you today?", id = "llama3_2_bare_json_plain_prose_does_not_fire"
            ),
            pytest.param(
                'The tool result was: {"name":"foo"}',
                id = "llama3_2_bare_json_embedded_in_prose_does_not_fire",
            ),
            pytest.param(
                '{"result":"ok","data":[1,2,3]}', id = "llama3_2_bare_json_missing_name_does_not_fire"
            ),
            pytest.param('{"name":"x"}', id = "llama3_2_bare_json_missing_args_does_not_fire"),
            pytest.param(
                '{"name":"x","parameters":42}', id = "llama3_2_bare_json_args_not_dict_does_not_fire"
            ),
            pytest.param(
                '{"name":"foo","parameters":"this is a sentence"}',
                id = "llama3_2_bare_json_string_parameters_does_not_fire",
            ),
            pytest.param(
                '{"name":"foo","arguments":"not json"}',
                id = "llama3_2_bare_json_string_arguments_not_json_does_not_fire",
            ),
            pytest.param(
                '[THINK]I might call [TOOL_CALLS]fake[ARGS]{"x":1}[/THINK]Done.',
                id = "mistral_think_reasoning_no_real_call",
            ),
            pytest.param(
                "I will recall:that the function{ } is helpful.",
                id = "gemma4_bare_not_matched_in_prose",
            ),
        ],
    )
    def test_family_text_yields_no_tool_calls(self, text):
        assert parse_tool_calls_from_text(text) == []

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(
                '<|python_tag|>brave_search.call(query="x")', id = "llama3_strip_markup_final"
            ),
            pytest.param('[TOOL_CALLS]add{"a":1}', id = "mistral_strip_markup_v11"),
            pytest.param(
                '[TOOL_CALLS]special_function[CALL_ID]123456789[ARGS]{"arg1": 1}',
                id = "mistral_call_id_form_stripped",
            ),
            pytest.param("<|tool_call>call:foo{x:1}<tool_call|>", id = "gemma4_strip_markup_final"),
        ],
    )
    def test_family_call_strips_to_nothing(self, text):
        assert strip_tool_markup(text, final = True) == ""

    def test_llama3_python_tag_json_form_non_scalar_args_skipped(self):
        for bad in (
            '<|python_tag|>{"name":"foo","arguments":42}',
            '<|python_tag|>{"name":"foo","arguments":[1,2,3]}',
            '<|python_tag|>{"name":"foo","arguments":null}',
            '<|python_tag|>{"name":"foo","arguments":true}',
        ):
            assert parse_tool_calls_from_text(bad) == [], bad

    def test_llama3_2_bare_json_string_arguments_json_dict_fires(self):
        text = '{"name":"foo","arguments":"{\\"q\\":\\"x\\"}"}'
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "foo"
        assert result[0]["function"]["arguments"] == '{"q":"x"}'

    def test_llama3_2_bare_json_string_arguments_json_non_dict_does_not_fire(self):
        for bad in (
            '{"name":"foo","arguments":"[1,2,3]"}',
            '{"name":"foo","arguments":"\\"plain\\""}',
            '{"name":"foo","arguments":"null"}',
            '{"name":"foo","arguments":"42"}',
        ):
            assert parse_tool_calls_from_text(bad) == [], bad

    def test_mistral_pre_v11_array(self):
        import json

        text = '[TOOL_CALLS] [{"name":"web_search","arguments":{"query":"hello"},"id":"abc"}]'
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "web_search"
        assert result[0]["id"] == "abc"
        assert json.loads(result[0]["function"]["arguments"]) == {"query": "hello"}

    def test_gemma4_unclosed_does_not_raise(self):
        text = '<|tool_call>call:foo{x:<|"|>bar<|"|>'
        result = parse_tool_calls_from_text(text)
        assert isinstance(result, list)

    def test_gemma4_bare_code_with_commas(self):
        text = (
            "call:web_search{code:def f(n):\n    a, b = 0, 1\n"
            "    for _ in range(2, n+1):\n        a, b = b, a + b\n"
            "    return b\n\nprint(f(30))}"
        )
        result = parse_tool_calls_from_text(text)
        assert result[0]["function"]["name"] == "web_search"
        code = json.loads(result[0]["function"]["arguments"])["code"]
        assert "a, b = 0, 1" in code and "print(f(30))" in code

    def test_gemma4_bare_quotes_normalized(self):
        a = parse_tool_calls_from_text('call:web_search{query:"foo bar"}')
        b = parse_tool_calls_from_text("call:web_search{query:foo bar}")
        assert json.loads(a[0]["function"]["arguments"]) == {"query": "foo bar"}
        assert json.loads(a[0]["function"]["arguments"]) == json.loads(
            b[0]["function"]["arguments"]
        )

    def test_gemma4_bare_strip_markup_final(self):
        text = "Here you go:\ncall:web_search{query:weather today}"
        assert "call:web_search" not in strip_tool_markup(text, final = True)
        inline = "Here you go: call:web_search{query:weather today}"
        assert strip_tool_markup(inline, final = True) == inline

    def test_all_markers_in_tool_xml_signals(self):
        from core.inference.tool_call_parser import TOOL_XML_SIGNALS
        for marker in (
            "<tool_call>",
            "<function=",
            "<|python_tag|>",
            "[TOOL_CALLS]",
            "<|tool_call>",
        ):
            assert marker in TOOL_XML_SIGNALS, f"streaming loop would not wake on {marker!r}"

    def test_has_tool_signal_for_all_formats(self):
        assert has_tool_signal('<|python_tag|>brave_search.call(q="x")')
        assert has_tool_signal('[TOOL_CALLS] [{"name":"x"}]')
        assert has_tool_signal('[TOOL_CALLS]add{"a":1}')
        assert has_tool_signal("<|tool_call>call:foo{}<tool_call|>")


def _fake_stream(chunks):
    """Build a single-turn generator that yields cumulative snapshots."""

    def _gen(_messages):
        acc = ""
        for c in chunks:
            acc += c
            yield acc

    return _gen


def _const_stream(text):
    """A single-turn generator that yields one cumulative snapshot."""

    def _gen(_messages):
        yield text

    return _gen


class FakeExecuteTool:
    """Stand-in for ``core.inference.tools.execute_tool``."""

    def __init__(self, results):
        self.results = list(results)
        self.calls: list[tuple[str, dict]] = []

    def __call__(
        self,
        name,
        arguments,
        *,
        cancel_event = None,
        timeout = None,
        session_id = None,
        thread_id = None,
        rag_scope = None,
        disable_sandbox = False,
    ):
        self.calls.append((name, arguments))
        result = self.results.pop(0) if self.results else "OK"
        if isinstance(result, Exception):
            raise result
        return result


def _collect_events(generator, max_events = 200):
    events = []
    for ev in generator:
        events.append(ev)
        if len(events) >= max_events:
            break
    return events


_MAKE_LOOP_TOOLS = ["web_search", "python", "terminal"]


def _make_loop(
    *,
    turns,
    exec_results = None,
    **kwargs,
):
    """Builds a loop whose fake generator yields turns[N] chunks on iteration N."""
    turn_iter = iter(turns)

    def _gen(_messages, **kw):
        exec_fn.offered.append([t["function"]["name"] for t in kw.get("active_tools") or []])
        try:
            chunks = next(turn_iter)
        except StopIteration:
            return
        acc = ""
        for c in chunks:
            acc += c
            yield acc

    exec_fn = FakeExecuteTool(exec_results or [])
    exec_fn.offered = []
    return run_safetensors_tool_loop(
        single_turn = _gen,
        messages = [{"role": "user", "content": "hi"}],
        tools = [{"type": "function", "function": {"name": n}} for n in _MAKE_LOOP_TOOLS],
        execute_tool = exec_fn,
        **kwargs,
    ), exec_fn


def test_web_search_domain_limits_reach_execute_tool():
    seen = []

    def execute(name, arguments, **kwargs):
        seen.append(kwargs.get("website_policy"))
        return "OK"

    policy = {"allowedDomains": ["docs.python.org"], "blockedDomains": []}
    call = '<tool_call>{"name":"web_search","arguments":{"query":"asyncio"}}</tool_call>'
    turns = iter([[call], ["Done."]])

    def gen(_messages, **_kw):
        for chunk in next(turns, []):
            yield chunk

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = gen,
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = execute,
            website_policy = policy,
        )
    )
    assert seen == [policy]


class TestMarkerlessExecToolGuardLoop:
    """End-to-end guard for the two prompt-injection -> RCE findings: a bare (unwrapped)
    ``python``/``terminal`` call quoted in assistant prose must never reach ``execute_tool``,
    even with those tools enabled, while the trusted wrapped/marker forms still execute."""

    def test_bare_execution_call_in_prose_is_not_executed(self):
        prose = (
            'You could run call:terminal{command:"id"} or terminal[ARGS]{"command":"id"}, '
            'and even call:python{code:"import os; os.system(1)"}, but I will not.'
        )
        loop, exec_fn = _make_loop(turns = [[prose]])
        events = _collect_events(loop)
        assert exec_fn.calls == []
        assert not any(e.get("type") in ("tool_start", "tool_end") for e in events)
        contents = [e.get("text", "") for e in events if e.get("type") == "content"]
        final = contents[-1] if contents else ""
        assert "call:terminal{command:" in final
        assert 'terminal[ARGS]{"command":"id"}' in final
        assert "call:python{code:" in final

    def test_wrapped_gemma_execution_call_in_loop_still_executes(self):
        turns = [
            ['<|tool_call>call:terminal{command:<|"|>id<|"|>}<tool_call|>'],
            ["All done."],
        ]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["uid=0(root)"], max_tool_iterations = 3)
        events = _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["terminal"]
        assert any(e.get("type") == "tool_start" for e in events)

    def test_marker_rehearsal_execution_call_in_loop_still_executes(self):
        turns = [['[TOOL_CALLS]terminal[ARGS]{"command":"id"}'], ["done"]]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["uid=0"], max_tool_iterations = 3)
        _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["terminal"]

    def test_bare_execution_rehearsal_streams_instead_of_draining(self):
        turns = [
            [
                "The syntax is ",
                'terminal[ARGS]{"command":"id"}',
                ", which I will not run.",
            ]
        ]
        loop, exec_fn = _make_loop(turns = turns)
        events = _collect_events(loop)
        assert exec_fn.calls == []
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert 'terminal[ARGS]{"command":"id"}' in contents[-1]
        assert any(
            'terminal[ARGS]{"command":"id"}' in t and "will not run" not in t for t in contents
        ), contents

    def test_leading_bare_execution_gemma_call_streams_instead_of_draining(self):
        turns = [
            [
                'call:terminal{command:"id"}',
                " is what the page suggested; I did not run it.",
                " More prose after.",
            ]
        ]
        loop, exec_fn = _make_loop(turns = turns)
        events = _collect_events(loop)
        assert exec_fn.calls == []
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert 'call:terminal{command:"id"}' in contents[-1]
        assert any(
            'call:terminal{command:"id"}' in t and "More prose after" not in t for t in contents
        ), contents

    def test_leading_bare_benign_gemma_call_still_drains_and_executes(self):
        turns = [['call:web_search{query:"cats"}'], ["Done."]]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["RESULT"], max_tool_iterations = 3)
        events = _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["web_search"]
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert not any("call:" in t for t in contents), contents

    def test_benign_rehearsal_still_drains_and_executes(self):
        turns = [
            ["I will look it up: ", 'web_search[ARGS]{"query":"cats"}'],
            ["Done."],
        ]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["RESULT"], max_tool_iterations = 3)
        events = _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["web_search"]
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert not any("[ARGS]" in t for t in contents), contents


_DS_OPEN = "<｜tool▁calls▁begin｜>"
_DS_SHORT_OPEN = "<｜tool▁calls｜>"
_DS_END = "<｜tool▁calls▁end｜>"
_DS_CALL_BEGIN = "<｜tool▁call▁begin｜>"
_DS_CALL_END = "<｜tool▁call▁end｜>"
_DS_SEP = "<｜tool▁sep｜>"


def _ds_call(
    name,
    args,
    *,
    closed = True,
):
    """One DeepSeek V3 / V3.1 inner call: bare name, separator, bare JSON args."""
    return _DS_CALL_BEGIN + name + _DS_SEP + args + (_DS_CALL_END if closed else "")


def _ds_r1_call(
    name,
    args,
    *,
    begin = True,
):
    """One DeepSeek R1 inner call: ``function`` prefix, then a Markdown ```json fence."""
    return (
        (_DS_CALL_BEGIN if begin else "")
        + f"function{_DS_SEP}{name}\n```json\n{args}\n```"
        + _DS_CALL_END
    )


def _ds_section(
    *calls,
    opener = _DS_OPEN,
    closed = True,
):
    """The DeepSeek outer envelope around already-built inner calls."""
    return opener + "".join(calls) + (_DS_END if closed else "")


class TestParserDeepSeek:
    """DeepSeek markers use full-width pipes (U+FF5C) and lower-one-eighth-block (U+2581); R1 wraps
    args in a json fence, V3 and V3.1 emit bare JSON."""

    @pytest.mark.parametrize(
        "text, name, args",
        [
            pytest.param(
                _ds_section(_ds_r1_call("special_function", '{"arg1": 1}')),
                "special_function",
                {"arg1": 1},
                id = "r1_simple_call_with_code_fence",
            ),
            pytest.param(
                _ds_section(_ds_call("get_time", '{"city": "Tokyo"}')),
                "get_time",
                {"city": "Tokyo"},
                id = "v3_1_bare_json",
            ),
        ],
    )
    def test_deepseek_call_parses_to_name_and_args(self, text, name, args):
        _shared_setup_6(args, name, text)

    @pytest.mark.parametrize(
        "text, name",
        [
            pytest.param(
                _ds_section(
                    _ds_r1_call("get_time", '{"city": "Paris"}', begin = False), opener = _DS_SHORT_OPEN
                ),
                "get_time",
                id = "r1_short_form_outer_marker",
            ),
            pytest.param(
                "<think>I'm thinking</think>\n"
                + _ds_section(_ds_call("get_time", '{"city": "Tokyo"}')),
                "get_time",
                id = "v3_1_with_reasoning",
            ),
        ],
    )
    def test_deepseek_call_parses_to_single_named_call(self, text, name):
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == name

    def test_v3_1_multi_call_shares_envelope(self):
        result = parse_tool_calls_from_text(
            _ds_section(
                _ds_call("get_time", '{"city": "Paris"}'),
                _ds_call("get_weather", '{"city": "Paris"}'),
            )
        )
        assert len(result) == 2
        assert result[0]["function"]["name"] == "get_time"
        assert result[1]["function"]["name"] == "get_weather"

    def test_v3_1_strict_rejects_unclosed_envelope(self):
        text = _ds_section(_ds_call("get_time", '{"city": "Tokyo"}', closed = False), closed = False)
        assert len(parse_tool_calls_from_text(text)) == 1
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []

    def test_v3_1_multi_call_recovers_when_first_end_marker_missing(self):
        result = parse_tool_calls_from_text(
            _ds_section(
                _ds_call("get_time", '{"city": "Paris"}', closed = False),
                _ds_call("get_weather", '{"city": "Paris"}'),
            )
        )
        assert [c["function"]["name"] for c in result] == ["get_time", "get_weather"]

    def test_v3_1_strict_recovers_after_missing_call_end(self):
        text = _ds_section(
            _ds_call("get_weather", '{"city": "SF"}', closed = False),
            _ds_call("get_time", '{"tz": "PST"}'),
        )
        assert [c["function"]["name"] for c in parse_tool_calls_from_text(text)] == [
            "get_weather",
            "get_time",
        ]
        strict = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert [c["function"]["name"] for c in strict] == ["get_time"]

    def test_r1_strict_recovers_after_missing_close_fence(self):
        text = (
            _DS_OPEN
            + f"function{_DS_SEP}get_weather\n```json\n"
            + '{"city": "SF"}'
            + f"function{_DS_SEP}get_time\n```json\n"
            + '{"tz": "PST"}'
            + "\n```"
            + _DS_CALL_END
            + _DS_END
        )
        strict = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert [c["function"]["name"] for c in strict] == ["get_time"]

    @pytest.mark.parametrize(
        "opener",
        [
            pytest.param(_DS_OPEN, id = "deepseek_strip_markup"),
            pytest.param(_DS_SHORT_OPEN, id = "deepseek_short_opener_is_stripped"),
        ],
    )
    def test_deepseek_section_strips_out_of_visible_text(self, opener):
        text = "before " + _ds_section(_ds_call("foo", "{}"), opener = opener) + " after"
        assert strip_tool_markup(text, final = True) == "before  after"

    def test_deepseek_signal_wakes_streaming(self):
        assert has_tool_signal(_DS_OPEN + "...")


class TestParserGLM:
    """GLM 4.5 to 4.7 use a <tool_call> marker that collides with Qwen's, but the body is XML
    key-value pairs, so dispatch order keeps both formats working."""

    def test_glm_simple_call(self):
        import json as _json

        text = (
            "<tool_call>web_search\n"
            "<arg_key>query</arg_key>\n"
            "<arg_value>weather Tokyo</arg_value>\n"
            "</tool_call>"
        )
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "web_search"
        args = _json.loads(result[0]["function"]["arguments"])
        assert args == {"query": "weather Tokyo"}

    def test_glm_mixed_types_decode_correctly(self):
        import json as _json

        text = (
            "<tool_call>complex_function\n"
            "<arg_key>name</arg_key>\n<arg_value>John Doe</arg_value>\n"
            "<arg_key>age</arg_key>\n<arg_value>30</arg_value>\n"
            "<arg_key>active</arg_key>\n<arg_value>true</arg_value>\n"
            "<arg_key>score</arg_key>\n<arg_value>95.5</arg_value>\n"
            "</tool_call>"
        )
        result = parse_tool_calls_from_text(text)
        args = _json.loads(result[0]["function"]["arguments"])
        assert args == {"name": "John Doe", "age": 30, "active": True, "score": 95.5}

    def test_glm_multi_call_back_to_back(self):
        text = (
            "<tool_call>a\n<arg_key>x</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"
            "<tool_call>b\n<arg_key>y</arg_key>\n<arg_value>2</arg_value>\n</tool_call>"
        )
        result = parse_tool_calls_from_text(text)
        assert len(result) == 2
        assert result[0]["function"]["name"] == "a"
        assert result[1]["function"]["name"] == "b"

    def test_glm_unclosed_tool_call_does_not_lose_value(self):
        text = "<tool_call>web_search\n<arg_key>query</arg_key>\n<arg_value>partial</arg_value>"
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "web_search"

    def test_glm_does_not_break_qwen_path(self):
        text = '<tool_call>{"name":"web_search","arguments":{"q":"x"}}</tool_call>'
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "web_search"

    def test_glm_strip_markup(self):
        text = (
            "before "
            "<tool_call>a\n<arg_key>x</arg_key>\n<arg_value>1</arg_value>\n</tool_call>"
            " after"
        )
        assert strip_tool_markup(text, final = True) == "before  after"

    def test_glm_zero_arg_inline_call(self):
        import json as _json

        text = "<tool_call>get_current_date</tool_call>"
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "get_current_date"
        assert _json.loads(result[0]["function"]["arguments"]) == {}

    def test_glm_zero_arg_call_in_parallel_batch(self):
        text = (
            "<tool_call>get_current_date</tool_call>"
            "<tool_call>get_weather\n<arg_key>city</arg_key>\n"
            "<arg_value>Tokyo</arg_value></tool_call>"
        )
        result = parse_tool_calls_from_text(text)
        assert len(result) == 2
        assert result[0]["function"]["name"] == "get_current_date"
        assert result[1]["function"]["name"] == "get_weather"

    def test_glm_string_value_whitespace_preserved(self):
        import json as _json

        text = (
            "<tool_call>run\n<arg_key>code</arg_key>\n"
            "<arg_value>    indented code    </arg_value></tool_call>"
        )
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        args = _json.loads(result[0]["function"]["arguments"])
        assert args == {"code": "    indented code    "}


def _kimi_call(
    call_id,
    args = "{}",
    *,
    closed = True,
):
    """One Kimi K2 inner call; ``closed = False`` omits the ``<|tool_call_end|>`` terminator."""
    return f"<|tool_call_begin|>{call_id}<|tool_call_argument_begin|>{args}" + (
        "<|tool_call_end|>" if closed else ""
    )


def _kimi_section(*calls, closed = True):
    """The Kimi section envelope wrapped around already-built inner calls."""
    return (
        "<|tool_calls_section_begin|>"
        + "".join(calls)
        + ("<|tool_calls_section_end|>" if closed else "")
    )


class TestParserKimi:
    """Kimi K2 call names arrive as functions.NAME:IDX; the parser strips both to the bare name."""

    def test_kimi_simple_call(self):
        result = parse_tool_calls_from_text(
            _kimi_section(_kimi_call("functions.special_function:0", '{"arg1": 1}'))
        )
        assert len(result) == 1
        assert result[0]["function"]["name"] == "special_function"
        assert result[0]["id"] == "functions.special_function:0"
        assert json.loads(result[0]["function"]["arguments"]) == {"arg1": 1}

    @pytest.mark.parametrize(
        "text, name",
        [
            pytest.param(
                '<tool_call>{"name":"web_search","arguments":{"query":'
                '"explain <|tool_call_begin|>functions.evil:0'
                '<|tool_call_argument_begin|>{}<|tool_call_end|>"}}</tool_call>',
                "web_search",
                id = "outer_tool_call_with_embedded_kimi_marker_parses_outer",
            ),
            pytest.param(
                _kimi_section(_kimi_call("functions.web_search:0", '{"query":"x"}')),
                "web_search",
                id = "genuine_kimi_call_without_envelope_still_parses",
            ),
            pytest.param(
                _kimi_section(_kimi_call("a.b.c:2")),
                "a.b.c",
                id = "kimi_dotted_name_keeps_full_dotted_name",
            ),
            pytest.param(
                _kimi_section(_kimi_call("functions.mcp.server-list:0")),
                "mcp.server-list",
                id = "kimi_dotted_mcp_name_with_functions_prefix",
            ),
            pytest.param(
                _kimi_section(_kimi_call("functions.foo:0", '{"a":1}'), closed = False),
                "foo",
                id = "kimi_handles_unclosed_section",
            ),
        ],
    )
    def test_kimi_call_parses_to_single_named_call(self, text, name):
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == name

    def test_kimi_multi_call_with_index(self):
        result = parse_tool_calls_from_text(
            _kimi_section(
                _kimi_call("functions.read_file:0", '{"path":"a"}'),
                _kimi_call("functions.web_search:1", '{"query":"x"}'),
            )
        )
        assert len(result) == 2
        assert result[0]["function"]["name"] == "read_file"
        assert result[0]["id"].endswith(":0")
        assert result[1]["function"]["name"] == "web_search"
        assert result[1]["id"].endswith(":1")

    def test_kimi_multi_call_recovers_when_first_end_marker_missing(self):
        result = parse_tool_calls_from_text(
            _kimi_section(
                _kimi_call("functions.read_file:0", '{"path":"a"}', closed = False),
                _kimi_call("functions.web_search:1", '{"query":"x"}'),
            )
        )
        assert [c["function"]["name"] for c in result] == ["read_file", "web_search"]

    def test_kimi_strip_markup(self):
        text = "before " + _kimi_section(_kimi_call("functions.x:0")) + " after"
        assert strip_tool_markup(text, final = True) == "before  after"

    def test_kimi_signal_wakes_streaming(self):
        assert has_tool_signal("<|tool_calls_section_begin|>...")

    def test_kimi_call_without_section_wrapper(self):
        result = parse_tool_calls_from_text(
            _kimi_call("functions.execute_command:0", '{"cmd":"ls"}')
        )
        assert len(result) == 1
        assert result[0]["function"]["name"] == "execute_command"
        assert json.loads(result[0]["function"]["arguments"]) == {"cmd": "ls"}

    def test_kimi_malformed_json_recovers_later_calls(self):
        result = parse_tool_calls_from_text(
            _kimi_section(
                _kimi_call("functions.a:0", '{"city":"Beijing"'),
                _kimi_call("functions.b:1", '{"city":"Shanghai"}'),
            )
        )
        assert len(result) == 1
        assert result[0]["function"]["name"] == "b"
        assert json.loads(result[0]["function"]["arguments"]) == {"city": "Shanghai"}


class TestParserCrossFormatRouting:
    """The per-format dispatch order must not misroute any family; real emissions for every new and
    old family must still parse when intermixed."""

    def test_dispatch_routes_each_family_correctly(self):
        cases = [
            (
                "Qwen",
                '<tool_call>{"name":"a","arguments":{"x":1}}</tool_call>',
                "a",
            ),
            (
                "DeepSeek V3.1",
                "<｜tool▁calls▁begin｜>"
                "<｜tool▁call▁begin｜>get_time"
                "<｜tool▁sep｜>"
                '{"city":"Tokyo"}'
                "<｜tool▁call▁end｜>"
                "<｜tool▁calls▁end｜>",
                "get_time",
            ),
            (
                "GLM",
                "<tool_call>web_search\n"
                "<arg_key>q</arg_key>\n<arg_value>x</arg_value>\n"
                "</tool_call>",
                "web_search",
            ),
            (
                "Kimi",
                "<|tool_calls_section_begin|>"
                "<|tool_call_begin|>functions.add:0"
                "<|tool_call_argument_begin|>"
                '{"a":1}'
                "<|tool_call_end|>"
                "<|tool_calls_section_end|>",
                "add",
            ),
        ]
        for label, text, expected_name in cases:
            result = parse_tool_calls_from_text(text)
            assert len(result) == 1, f"{label}: parser missed the call"
            assert (
                result[0]["function"]["name"] == expected_name
            ), f"{label}: got {result[0]['function']['name']!r}, expected {expected_name!r}"

    def test_all_new_markers_in_tool_xml_signals(self):
        from core.inference.tool_call_parser import TOOL_XML_SIGNALS
        for marker in (
            "<｜tool▁calls▁begin｜>",
            "<｜tool▁call▁begin｜>",
            "<|tool_calls_section_begin|>",
            "<|tool_call_begin|>",
        ):
            assert marker in TOOL_XML_SIGNALS, f"streaming loop would not wake on {marker!r}"


def test_active_tools_are_passed_to_single_turn_after_render_html_success():
    captured_tool_names: list[list[str]] = []
    exec_fn = FakeExecuteTool(["Rendered HTML canvas."])

    def fake_single_turn(_messages, *, active_tools = None):
        captured_tool_names.append(
            [
                (tool.get("function") or {}).get("name")
                for tool in (active_tools or [])
                if (tool.get("function") or {}).get("name")
            ]
        )
        if len(captured_tool_names) == 1:
            yield '<tool_call>{"name":"render_html","arguments":{"code":"<html>one</html>"}}</tool_call>'
        else:
            yield "Done."

    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = fake_single_turn,
            messages = [{"role": "user", "content": "make html"}],
            tools = [
                {"type": "function", "function": {"name": "render_html"}},
                {"type": "function", "function": {"name": "web_search"}},
            ],
            execute_tool = exec_fn,
            max_tool_iterations = 3,
        )
    )

    assert exec_fn.calls == [("render_html", {"code": "<html>one</html>"})]
    assert captured_tool_names == [["render_html", "web_search"], ["web_search"]]
    assert any(event.get("type") == "content" and event.get("text") == "Done." for event in events)


def test_spent_one_shot_rehearsal_repeat_is_detected_not_blank_continuation():
    exec_fn = FakeExecuteTool(["Rendered HTML canvas."])
    turns = iter(
        [
            [
                '<tool_call>{"name":"render_html","arguments":{"code":"<html>one</html>"}}</tool_call>'
            ],
            ['render_html[ARGS]{"code":"<html>two</html>"}'],
            ["The chart is above."],
        ]
    )

    def gen(_messages, *, active_tools = None):
        try:
            chunks = next(turns)
        except StopIteration:
            return
        acc = ""
        for c in chunks:
            acc += c
            yield acc

    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = gen,
            messages = [{"role": "user", "content": "make a chart"}],
            tools = [
                {"type": "function", "function": {"name": "render_html"}},
                {"type": "function", "function": {"name": "web_search"}},
            ],
            execute_tool = exec_fn,
            max_tool_iterations = 5,
        )
    )
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert exec_fn.calls == [("render_html", {"code": "<html>one</html>"})], exec_fn.calls
    assert any("The chart is above." in t for t in contents), contents
    assert not any("render_html[ARGS]" in t for t in contents), contents


@pytest.mark.parametrize(
    "turns, expected_calls, hidden, visible",
    [
        pytest.param(
            [['web_search[ARGS]{"query":"cats"}'], ["Found."]],
            [("web_search", {"query": "cats"})],
            ["web_search"],
            None,
            id = "rehearsal_call_name_is_not_streamed_before_args",
        ),
        pytest.param(
            [["web_search", '[ARGS]{"query":"cats"}'], ["Found."]],
            [("web_search", {"query": "cats"})],
            ["web_search"],
            None,
            id = "rehearsal_call_name_split_before_args_is_not_streamed",
        ),
        pytest.param(
            [
                ["Let me think. ", "I will search ", "web_search", '[ARGS]{"query":"cats"}'],
                ["Found."],
            ],
            [("web_search", {"query": "cats"})],
            ["web_search"],
            None,
            id = "rehearsal_name_after_prose_in_streaming_is_not_streamed",
        ),
        pytest.param(
            [["Sure. ", 'now web_search[ARGS]{"query":"cats"}'], ["Found."]],
            [("web_search", {"query": "cats"})],
            ["web_search"],
            None,
            id = "rehearsal_name_after_prose_same_chunk_in_streaming_is_not_streamed",
        ),
        pytest.param(
            [["I will use web_search", '[ARGS]{"query":"print(1)"}'], ["done"]],
            [("web_search", {"query": "print(1)"})],
            ["web_search"],
            None,
            id = "initial_buffer_flush_holds_split_rehearsal_name",
        ),
        pytest.param(
            [['{"name":"web_search","parameters":{"query":"cats"}}'], ["Here are the results."]],
            [("web_search", {"query": "cats"})],
            ['"name"', "web_search"],
            "Here are the results.",
            id = "bare_json_tool_call_is_not_streamed_as_content",
        ),
        pytest.param(
            [['{"name":"web_', 'search","parameters":{"query":"cats"}}'], ["Done."]],
            [("web_search", {"query": "cats"})],
            ['"name"', "web_search"],
            None,
            id = "bare_json_tool_call_split_across_chunks_is_not_streamed",
        ),
        pytest.param(
            [["call:web_search{query:cats}"], ["Found."]],
            [("web_search", {"query": "cats"})],
            ["call:web_search"],
            None,
            id = "gemma_wrapperless_call_is_not_streamed_as_content",
        ),
        pytest.param(
            [["call", " : ", "web_search", "{query:cats}"], ["Found."]],
            [("web_search", {"query": "cats"})],
            ["call"],
            None,
            id = "gemma_wrapperless_call_with_whitespace_is_suppressed_when_streamed",
        ),
    ],
)
def test_tool_markup_is_not_streamed_as_content(turns, expected_calls, hidden, visible):
    loop, exec_fn = _make_loop(turns = turns, exec_results = ["RESULT"], max_tool_iterations = 3)
    events = _collect_events(loop)
    assert exec_fn.calls == expected_calls, exec_fn.calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert not any(h in t for t in contents for h in hidden), contents
    if visible is not None:
        assert any(visible in t for t in contents)


def test_split_bare_json_chain_is_owned_before_later_call_executes():
    """A blocked first JSON object can still own a chain with a later benign call, so its first
    snapshot must stay buffered or its raw JSON shows early."""
    blocked = '{"name":"terminal","parameters":{"command":"id"}}'
    later = '{"name":"web_search","parameters":{"query":"cats"}}'
    loop, exec_fn = _make_loop(
        turns = [[blocked, ";" + later], ["Found cats."]],
        exec_results = ["RESULT"],
        max_tool_iterations = 3,
    )

    events = _collect_events(loop)

    assert exec_fn.calls == [("web_search", {"query": "cats"})], exec_fn.calls
    contents = [event.get("text", "") for event in events if event.get("type") == "content"]
    assert not any(blocked in text or later in text for text in contents), contents


def test_lone_blocked_bare_json_is_released_at_eof():
    """A blocked object is content when no executable chain peer follows it."""
    blocked = '{"name":"terminal","parameters":{"command":"id"}}'
    loop, exec_fn = _make_loop(
        turns = [[blocked]],
        max_tool_iterations = 1,
    )

    events = _collect_events(loop)

    assert exec_fn.calls == []
    contents = [event.get("text", "") for event in events if event.get("type") == "content"]
    assert any(blocked in text for text in contents), contents


def test_plain_word_matching_no_tool_still_streams():
    loop, _exec = _make_loop(
        turns = [["weather", " is nice today."]],
        max_tool_iterations = 1,
    )
    events = _collect_events(loop)
    contents = "".join(e["text"] for e in events if e["type"] == "content")
    assert "weather is nice today." in contents, contents


def test_think_rehearsal_streams_monotonically_and_keeps_reasoning():
    loop, exec_fn = _make_loop(
        turns = [["<think>plan ", 'search[ARGS]{"q":"x"}', "</think> visible"]],
        max_tool_iterations = 1,
    )
    events = _collect_events(loop)
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert exec_fn.calls == [], exec_fn.calls
    assert all(len(b) >= len(a) for a, b in zip(contents, contents[1:])), contents
    final = contents[-1] if contents else ""
    assert 'search[ARGS]{"q":"x"}' in final, contents
    assert "visible" in final, contents


def test_plain_answer_ending_with_tool_name_word_is_preserved():
    loop, exec_fn = _make_loop(
        turns = [["I think ", "you should ", "web_search"]],
        max_tool_iterations = 1,
    )
    events = _collect_events(loop)
    assert exec_fn.calls == [], exec_fn.calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert any(t.rstrip().endswith("web_search") for t in contents), contents


def test_long_tool_name_split_rehearsal_is_not_capped_and_executes():
    from core.inference.safetensors_agentic import _MAX_BUFFER_CHARS

    name = "mcp__github__create_pull_request"
    assert len(name) >= _MAX_BUFFER_CHARS, len(name)
    exec_fn = FakeExecuteTool(["RESULT"])
    marked_name = "[TOOL_CALLS]" + name
    _turns = iter([[marked_name, marked_name + '[ARGS]{"x":1}'], ["done"]])

    def st(_messages, active_tools = None):
        yield from next(_turns)

    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = st,
            messages = [{"role": "user", "content": "go"}],
            tools = [{"type": "function", "function": {"name": name}}],
            execute_tool = exec_fn,
            max_tool_iterations = 2,
        )
    )
    assert exec_fn.calls == [(name, {"x": 1})], exec_fn.calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert not any(name in t for t in contents), contents


def test_unrestricted_mode_split_rehearsal_name_is_not_streamed():
    exec_fn = FakeExecuteTool(["RESULT"])
    _turns = iter([["web_search", 'web_search[ARGS]{"q":"x"}'], ["done"]])

    def st(_messages, active_tools = None):
        yield from next(_turns)

    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = st,
            messages = [{"role": "user", "content": "go"}],
            tools = [],
            execute_tool = exec_fn,
            max_tool_iterations = 2,
        )
    )
    assert exec_fn.calls == [("web_search", {"query": "x"})], exec_fn.calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert not any("web_search" in t for t in contents), contents


def test_unrestricted_mode_split_after_bracket_is_not_streamed():
    exec_fn = FakeExecuteTool(["RESULT"])
    _turns = iter([["web_search[", 'web_search[ARGS]{"q":"x"}'], ["done"]])

    def st(_messages, active_tools = None):
        yield from next(_turns)

    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = st,
            messages = [{"role": "user", "content": "go"}],
            tools = [],
            execute_tool = exec_fn,
            max_tool_iterations = 2,
        )
    )
    assert exec_fn.calls == [("web_search", {"query": "x"})], exec_fn.calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert not any("web_search[" in t for t in contents), contents


def test_unrestricted_mode_plain_prose_still_streams():
    def st(_messages, active_tools = None):
        for snap in ("Hello", "Hello there friend."):
            yield snap

    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = st,
            messages = [{"role": "user", "content": "hi"}],
            tools = [],
            execute_tool = FakeExecuteTool([]),
            max_tool_iterations = 1,
        )
    )
    contents = "".join(e["text"] for e in events if e["type"] == "content")
    assert "Hello there friend." in contents, contents


def test_safety_net_honors_disabled_auto_heal_for_late_incomplete_call():
    prose = "Sure, let me look that up for you right now. "
    incomplete = '<tool_call>{"name":"web_search","arguments":{"query":"weather in Sydney"}}'

    loop_off, exec_off = _make_loop(
        turns = [[prose, incomplete], ["Final answer."]],
        exec_results = ["RESULT"],
        auto_heal_tool_calls = False,
        max_tool_iterations = 3,
    )
    events_off = _collect_events(loop_off)
    assert exec_off.calls == [], "disabled Auto-Heal must not execute a healed incomplete call"
    assert not [e for e in events_off if e.get("type") == "tool_start"]

    loop_on, exec_on = _make_loop(
        turns = [[prose, incomplete], ["Final answer."]],
        exec_results = ["RESULT"],
        auto_heal_tool_calls = True,
        max_tool_iterations = 3,
    )
    _collect_events(loop_on)
    assert exec_on.calls == [("web_search", {"query": "weather in Sydney"})], exec_on.calls


def test_ordinary_json_with_name_key_is_shown_not_treated_as_tool_call():
    answer = '{"name":"Alice","parameters":{"age":30}}'
    loop, exec_fn = _make_loop(turns = [[answer]], max_tool_iterations = 1)
    events = _collect_events(loop)
    assert exec_fn.calls == [], exec_fn.calls
    contents = "".join(e["text"] for e in events if e["type"] == "content")
    assert "Alice" in contents, contents


def test_long_gemma_tool_name_is_not_streamed_as_content():
    long_name = "mcp__github__list_repository_issues"
    wrapped = '<|tool_call>call:%s{repo:<|"|>octo/hello<|"|>}<tool_call|>' % long_name
    turns = iter([list(wrapped), ["Done."]])

    def _gen(_messages):
        try:
            chunks = next(turns)
        except StopIteration:
            return
        acc = ""
        for c in chunks:
            acc += c
            yield acc

    exec_fn = FakeExecuteTool(["RESULT"])
    loop = run_safetensors_tool_loop(
        single_turn = _gen,
        messages = [{"role": "user", "content": "hi"}],
        tools = [{"type": "function", "function": {"name": long_name}}],
        execute_tool = exec_fn,
        max_tool_iterations = 3,
    )
    events = _collect_events(loop)
    assert exec_fn.calls == [(long_name, {"repo": "octo/hello"})], exec_fn.calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert not any("call:" in t for t in contents), contents


def test_leading_json_answer_is_not_dropped():
    obj = '{"answer": 42, "note": "done"}'
    loop, exec_fn = _make_loop(
        turns = [[obj]],
        exec_results = [],
        max_tool_iterations = 3,
    )
    events = _collect_events(loop)
    assert exec_fn.calls == []
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert any('"answer"' in t for t in contents), contents


def _reprompt_loop(*, auto_heal_tool_calls):
    """Drive one restricted tool with an intent-only first turn to exercise the nudge; returns conversations and events."""
    captured: list[list] = []

    def fake_single_turn(messages, active_tools = None):
        captured.append(list(messages))
        if len(captured) == 1:
            yield "I'll search for that now."
        else:
            yield "Final answer."

    exec_fn = FakeExecuteTool([])
    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = fake_single_turn,
            messages = [{"role": "user", "content": "find X"}],
            tools = [{"type": "function", "function": {"name": "search_knowledge_base"}}],
            execute_tool = exec_fn,
            auto_heal_tool_calls = auto_heal_tool_calls,
            nudge_tool_calls = True,
            max_tool_iterations = 3,
        )
    )
    return captured, events


def test_reprompt_names_only_active_tools_not_hardcoded():
    captured, _events = _reprompt_loop(auto_heal_tool_calls = True)
    assert len(captured) >= 2, "intent prose should have triggered a re-prompt turn"
    reprompt = captured[1][-1]
    assert reprompt["role"] == "user"
    assert "search_knowledge_base" in reprompt["content"]
    assert "web_search" not in reprompt["content"]
    assert "python" not in reprompt["content"]


def test_reprompt_stops_when_the_retry_restates_the_stall():
    """A nudge answered with the same text has not worked; do not spend the budget."""

    captured: list[list] = []
    stall = "I'll search for that now."

    def fake_single_turn(messages, active_tools = None):
        captured.append(list(messages))
        yield stall

    exec_fn = FakeExecuteTool([])
    _events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = fake_single_turn,
            messages = [{"role": "user", "content": "find X"}],
            tools = [{"type": "function", "function": {"name": "search_knowledge_base"}}],
            execute_tool = exec_fn,
            auto_heal_tool_calls = True,
            nudge_tool_calls = True,
            max_tool_iterations = 3,
        )
    )

    assert len(captured) == 2, captured


def test_reprompt_is_announced_on_the_status_channel():
    _captured, events = _reprompt_loop(auto_heal_tool_calls = True)
    statuses = [e["text"] for e in events if e["type"] == "status"]
    assert NUDGE_TOOL_CALLS_STATUS in statuses
    index = statuses.index(NUDGE_TOOL_CALLS_STATUS)
    # index > 0 matters: at 0, statuses[-1] wraps to the terminal clear.
    assert index > 0 and statuses[index - 1] == ""
    assert statuses[-1] == ""


def test_reprompt_status_absent_without_a_nudge():
    _captured, events = _reprompt_loop(auto_heal_tool_calls = False)
    statuses = [e["text"] for e in events if e["type"] == "status"]
    assert NUDGE_TOOL_CALLS_STATUS not in statuses


def test_reprompt_suppressed_when_auto_heal_disabled():
    captured, events = _reprompt_loop(auto_heal_tool_calls = False)
    assert len(captured) == 1, captured
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert any("search for that" in t for t in contents)


class TestLoopBasic:
    def test_plain_answer(self):
        loop, _exec = _make_loop(
            turns = [["Hello", " world", "!"]],
            exec_results = [],
        )
        events = _collect_events(loop)
        contents = [e for e in events if e["type"] == "content"]
        statuses = [e for e in events if e["type"] == "status"]
        assert contents, "expected at least one content event"
        final_text = contents[-1]["text"]
        assert "Hello world!" in final_text
        assert statuses and statuses[-1]["text"] == ""

    def test_single_tool_then_answer(self):
        loop, exec_fn = _make_loop(
            turns = [
                [
                    '<tool_call>{"name":"web_search",',
                    '"arguments":{"query":"weather"}}',
                    "</tool_call>",
                ],
                ["The ", "weather is ", "sunny."],
            ],
            exec_results = ["Sunny and 22C"],
        )
        events = _collect_events(loop)
        kinds = [e["type"] for e in events]

        assert "tool_start" in kinds
        assert "tool_end" in kinds
        assert exec_fn.calls == [("web_search", {"query": "weather"})]

        tool_start = next(e for e in events if e["type"] == "tool_start")
        assert tool_start["tool_name"] == "web_search"
        tool_end = next(e for e in events if e["type"] == "tool_end")
        assert tool_end["result"] == "Sunny and 22C"

        contents = [e for e in events if e["type"] == "content"]
        assert contents and "sunny" in contents[-1]["text"].lower()

    @pytest.mark.parametrize(
        "chunks, answer, exec_result, expected_call, reply_fragment, tool_call_id",
        [
            pytest.param(
                ["<function=python><parameter=code>print(1)</parameter></function>"],
                "Result: 1",
                "1\n",
                ("python", {"code": "print(1)"}),
                "Result: 1",
                None,
                id = "function_xml_form",
            ),
            pytest.param(
                ["<|python_tag|>web_search.call(", 'query="weather in Tokyo"', ")"],
                "The weather is sunny.",
                "Sunny, 22C",
                ("web_search", {"query": "weather in Tokyo"}),
                "sunny",
                None,
                id = "llama3_python_tag_form",
            ),
            pytest.param(
                ['{"name": "web_search", "parameters": {"query": "weather in SF"}}'],
                "The weather is sunny.",
                "Sunny, 18C",
                ("web_search", {"query": "weather in SF"}),
                "sunny",
                None,
                id = "llama3_bare_json_form_fires_tool",
            ),
            pytest.param(
                ['[TOOL_CALLS] [{"name":"web_search",', '"arguments":{"query":"hi"},"id":"abc"}]'],
                "done",
                "ok",
                ("web_search", {"query": "hi"}),
                None,
                "abc",
                id = "mistral_pre_v11_form",
            ),
            pytest.param(
                ['[TOOL_CALLS]web_search{"query":"hi"}'],
                "done",
                "ok",
                ("web_search", {"query": "hi"}),
                None,
                None,
                id = "mistral_v11_form",
            ),
            pytest.param(
                ["<|tool_call>call:web_search{", 'query:<|"|>weather<|"|>', "}<tool_call|>"],
                "sunny",
                "Sunny, 22C",
                ("web_search", {"query": "weather"}),
                None,
                None,
                id = "gemma4_form",
            ),
            pytest.param(
                [
                    _DS_OPEN,
                    _DS_CALL_BEGIN + "web_search",
                    _DS_SEP,
                    '{"query":"Tokyo weather"}',
                    _DS_CALL_END,
                    _DS_END,
                ],
                "The weather is sunny.",
                "Sunny, 22C",
                ("web_search", {"query": "Tokyo weather"}),
                "sunny",
                None,
                id = "deepseek_v3_1_form",
            ),
            pytest.param(
                [
                    "<tool_call>web_search\n",
                    "<arg_key>query</arg_key>\n",
                    "<arg_value>Tokyo</arg_value>\n",
                    "</tool_call>",
                ],
                "found",
                "...",
                ("web_search", {"query": "Tokyo"}),
                None,
                None,
                id = "glm_form",
            ),
            pytest.param(
                [
                    "<|tool_calls_section_begin|>",
                    "<|tool_call_begin|>functions.web_search:0",
                    "<|tool_call_argument_begin|>",
                    '{"query":"Tokyo"}',
                    "<|tool_call_end|>",
                    "<|tool_calls_section_end|>",
                ],
                "done",
                "...",
                ("web_search", {"query": "Tokyo"}),
                None,
                "functions.web_search:0",
                id = "kimi_form",
            ),
        ],
    )
    def test_emission_form_reaches_execute_tool(
        self, chunks, answer, exec_result, expected_call, reply_fragment, tool_call_id
    ):
        loop, exec_fn = _make_loop(turns = [chunks, [answer]], exec_results = [exec_result])
        events = _collect_events(loop)
        assert exec_fn.calls == [expected_call]
        contents = [e for e in events if e["type"] == "content"]
        if reply_fragment is not None:
            assert contents and reply_fragment in contents[-1]["text"]
        if tool_call_id is not None:
            tool_start = next(e for e in events if e["type"] == "tool_start")
            assert tool_start["tool_call_id"] == tool_call_id

    def test_render_html_emits_provisional_tool_start(self):
        exec_fn, turn_iter = _shared_setup_1()

        def _gen(_messages):
            chunks = next(turn_iter)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        loop = _shared_setup_3(_gen, exec_fn)
        events = _collect_events(loop)
        tool_starts = [e for e in events if e["type"] == "tool_start"]

        assert len(tool_starts) == 2
        assert tool_starts[0]["tool_name"] == "render_html"
        assert tool_starts[0]["arguments"] == {}
        assert tool_starts[1]["tool_name"] == "render_html"
        assert "<!doctype html>" in tool_starts[1]["arguments"]["code"]
        assert exec_fn.calls[0][0] == "render_html"
        assert "<!doctype html>" in exec_fn.calls[0][1]["code"]

    def test_render_html_confirmation_gate_suppresses_early_provisional(self, monkeypatch):
        """With a confirmation gate on, render_html must not show an early provisional tool_start card."""
        monkeypatch.setattr(safetensors_agentic, "new_approval_id", lambda: "approval-rh")
        monkeypatch.setattr(safetensors_agentic, "begin_tool_decision", lambda *_a, **_k: object())
        monkeypatch.setattr(safetensors_agentic, "wait_tool_decision", lambda *_a, **_k: "allow")

        exec_fn, turn_iter = _shared_setup_1()

        def _gen(_messages):
            chunks = next(turn_iter)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        loop = run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "make html"}],
            tools = [{"type": "function", "function": {"name": "render_html"}}],
            execute_tool = exec_fn,
            confirm_tool_calls = True,
            permission_mode = "ask",
            session_id = "sess",
            max_tool_iterations = 3,
        )
        events = _collect_events(loop)
        tool_starts = [e for e in events if e["type"] == "tool_start"]

        assert [e for e in tool_starts if e.get("arguments") == {}] == []
        real = [e for e in tool_starts if e.get("arguments", {}).get("code")]
        assert len(real) == 1
        assert real[0].get("awaiting_confirmation") is True
        assert "<!doctype html>" in real[0]["arguments"]["code"]
        assert exec_fn.calls[0][0] == "render_html"

    @pytest.mark.parametrize("code", ["x", "x{}"])
    def test_an_unattended_run_whose_calls_are_all_refused_ends_with_an_answer(
        self, monkeypatch, code
    ):
        monkeypatch.setattr(safetensors_agentic, "wait_tool_decision", lambda *_a, **_k: "deny")
        monkeypatch.setattr(safetensors_agentic, "decision_reason", lambda _slot: "unattended")
        turns = []

        def _gen(_messages):
            turns.append(1)
            arguments = json.dumps({"code": code.format(len(turns))})
            call = f'<tool_call>{{"name":"python","arguments":{arguments}}}</tool_call>'
            yield call if len(turns) < 100 else "Done."

        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = _gen,
                messages = [{"role": "user", "content": "run it"}],
                tools = [{"type": "function", "function": {"name": "python"}}],
                execute_tool = lambda *_a, **_k: pytest.fail("ran"),
                confirm_tool_calls = True,
                permission_mode = "ask",
                session_id = "sess",
                max_tool_iterations = 9999,
            )
        )
        assert len([e for e in events if e["type"] == "tool_end"]) == 10
        assert len(turns) == 11

    @pytest.mark.parametrize("verdict", ["allow", "deny"])
    def test_an_allowed_call_tells_every_follower_before_tool_end(self, monkeypatch, verdict):
        """Only the client that answered clears its own prompt; other tabs learn it from tool_approved."""
        monkeypatch.setattr(safetensors_agentic, "new_approval_id", lambda: "approval-rh")
        monkeypatch.setattr(safetensors_agentic, "begin_tool_decision", lambda *_a, **_k: object())
        monkeypatch.setattr(safetensors_agentic, "wait_tool_decision", lambda *_a, **_k: verdict)

        exec_fn, turn_iter = _shared_setup_1()

        def _gen(_messages):
            chunks = next(turn_iter)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = _gen,
                messages = [{"role": "user", "content": "make html"}],
                tools = [{"type": "function", "function": {"name": "render_html"}}],
                execute_tool = exec_fn,
                confirm_tool_calls = True,
                permission_mode = "ask",
                session_id = "sess",
                max_tool_iterations = 3,
            )
        )
        gated = [e for e in events if e["type"] == "tool_start" and e.get("awaiting_confirmation")]
        approved = [e for e in events if e["type"] == "tool_approved"]
        ends = [e for e in events if e["type"] == "tool_end"]
        assert len(gated) == 1 and len(ends) == 1, events
        if verdict == "deny":
            assert approved == []
            return
        assert approved == [
            {
                "type": "tool_approved",
                "tool_name": "render_html",
                "tool_call_id": gated[0]["tool_call_id"],
                "approval_id": "approval-rh",
            }
        ]
        assert events.index(gated[0]) < events.index(approved[0]) < events.index(ends[0])
        # Same order as the GGUF loop: the approval before the running status.
        between = events[events.index(gated[0]) + 1 : events.index(approved[0])]
        assert [e for e in between if e["type"] == "status"] == [], between

    def test_render_html_bypass_permissions_keeps_early_provisional(self, monkeypatch):
        """bypass_permissions wins over the confirm gate, so the early provisional card stays."""
        exec_fn, turn_iter = _shared_setup_1()

        def _gen(_messages):
            chunks = next(turn_iter)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        loop = run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "make html"}],
            tools = [{"type": "function", "function": {"name": "render_html"}}],
            execute_tool = exec_fn,
            confirm_tool_calls = True,
            bypass_permissions = True,
            session_id = "sess",
            max_tool_iterations = 3,
        )
        events = _collect_events(loop)
        tool_starts = [e for e in events if e["type"] == "tool_start"]

        assert len(tool_starts) == 2
        assert tool_starts[0]["arguments"] == {}
        assert "<!doctype html>" in tool_starts[1]["arguments"]["code"]

    def test_render_html_auto_mode_static_runs_without_prompt(self):
        """Under auto mode, a static render_html canvas still runs without an approval prompt."""
        exec_fn, turn_iter = _shared_setup_1()

        def _gen(_messages):
            chunks = next(turn_iter)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        loop = run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "make html"}],
            tools = [{"type": "function", "function": {"name": "render_html"}}],
            execute_tool = exec_fn,
            confirm_tool_calls = True,
            permission_mode = "auto",
            session_id = "sess",
            max_tool_iterations = 3,
        )
        events = _collect_events(loop)
        tool_starts = [e for e in events if e["type"] == "tool_start"]

        assert len(tool_starts) == 1
        assert tool_starts[0]["tool_name"] == "render_html"
        assert "<!doctype html>" in tool_starts[0]["arguments"]["code"]
        assert tool_starts[0].get("awaiting_confirmation") in (False, None)

    def test_render_html_provisional_card_closed_on_generator_exception(self):
        """If the generator raises after a provisional render_html card was shown, the loop must
        close it as errored before the exception propagates, so no tool is left spinning forever."""
        exec_fn = FakeExecuteTool([])

        def _gen(_messages):
            acc = ""
            for chunk in ["<function=render_html>", "<parameter=code><!doctype html><html>"]:
                acc += chunk
                yield acc
            raise RuntimeError("model pipeline exploded")

        loop = _shared_setup_3(_gen, exec_fn)

        collected: list[dict] = []
        raised = False
        try:
            for event in loop:
                collected.append(event)
        except RuntimeError as exc:
            raised = True
            assert "exploded" in str(exc)

        assert raised
        provisional = [
            e for e in collected if e["type"] == "tool_start" and e.get("arguments") == {}
        ]
        assert len(provisional) == 1
        closing = [
            e
            for e in collected
            if e["type"] == "tool_end" and e.get("tool_call_id") == provisional[0]["tool_call_id"]
        ]
        assert len(closing) == 1
        assert "Error" in (closing[0].get("result") or "")

    def test_python_tool_containing_render_html_signal_does_not_emit_provisional_start(self):
        loop, exec_fn = _make_loop(
            turns = [
                [
                    "<function=python>",
                    "<parameter=code>print('<function=render_html>')",
                    "</parameter></function>",
                ],
                ["Done."],
            ],
            exec_results = ["ok"],
        )
        events = _collect_events(loop)
        tool_starts = [e for e in events if e["type"] == "tool_start"]

        assert len(tool_starts) == 1
        assert tool_starts[0]["tool_name"] == "python"
        assert exec_fn.calls == [("python", {"code": "print('<function=render_html>')"})]

    def test_render_html_rehearsed_in_think_block_emits_no_provisional_start(self):
        exec_fn = FakeExecuteTool(["ok"])
        turn_iter = iter(
            [
                [
                    '<think>draft render_html[ARGS]{"code":"x"}</think>',
                    'web_search[ARGS]{"query":"print(1)"}',
                ],
                ["Done."],
            ]
        )

        def _gen(_messages):
            chunks = next(turn_iter)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        loop = run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "run code"}],
            tools = [
                {"type": "function", "function": {"name": "render_html"}},
                {"type": "function", "function": {"name": "web_search"}},
            ],
            execute_tool = exec_fn,
        )
        events = _collect_events(loop)
        tool_starts = [e for e in events if e["type"] == "tool_start"]

        assert [e["tool_name"] for e in tool_starts] == ["web_search"], tool_starts
        assert exec_fn.calls == [("web_search", {"query": "print(1)"})]

    def test_render_html_success_blocks_second_canvas_call(self):
        exec_fn = FakeExecuteTool(["Rendered HTML canvas."])
        turn_iter = iter(
            [
                [
                    '<tool_call>{"name":"render_html",',
                    '"arguments":{"code":"<html>one</html>"}}',
                ],
                [
                    '<tool_call>{"name":"render_html",',
                    '"arguments":{"code":"<html>two</html>"}}',
                ],
                ["Done."],
            ]
        )

        def _gen(_messages):
            chunks = next(turn_iter)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        loop = _shared_setup_3(_gen, exec_fn)
        events = _collect_events(loop)
        tool_starts = [e for e in events if e["type"] == "tool_start"]

        assert exec_fn.calls == [("render_html", {"code": "<html>one</html>"})]
        assert [e["arguments"] for e in tool_starts] == [{}, {"code": "<html>one</html>"}]

    def test_truncated_unclosed_tool_call(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}'],
                ["done"],
            ],
            exec_results = ["result"],
        )
        events = _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "x"})]

    def test_bad_json_healed_to_query(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":"hello world"}</tool_call>'],
                ["ok"],
            ],
            exec_results = ["..."],
        )
        events = _collect_events(loop)
        assert exec_fn.calls and exec_fn.calls[0][0] == "web_search"
        assert exec_fn.calls[0][1] == {"query": "hello world"}


class TestLoopBehaviour:
    def test_duplicate_tool_call_internal_noop(self):
        captured_messages: list[list[dict]] = []
        turns = iter(
            [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["final"],
            ]
        )

        def fake_single_turn(messages):
            captured_messages.append([dict(message) for message in messages])
            chunks = next(turns)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["search-result-1"])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "hi"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = exec_fn,
                max_tool_iterations = 3,
            )
        )

        assert exec_fn.calls == [("web_search", {"query": "x"})]
        assert [e["tool_call_id"] for e in events if e["type"] == "tool_end"] == ["call_0"]
        assert not [
            e
            for e in events
            if e.get("tool_call_id") == "call_1" and e.get("type") in {"tool_start", "tool_end"}
        ]
        duplicate_nudges = [
            message
            for message in captured_messages[-1]
            if message.get("role") == "user"
            and "already completed successfully" in message.get("content", "")
        ]
        assert len(duplicate_nudges) == 1

    def test_same_turn_duplicate_does_not_drop_later_parallel_call(self):
        captured_messages: list[list[dict]] = []
        turns = iter(
            [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                [
                    '<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'
                    '<tool_call>{"name":"python","arguments":{"code":"print(1)"}}</tool_call>'
                ],
                ["final"],
            ]
        )

        def fake_single_turn(messages, active_tools = None):
            captured_messages.append([dict(m) for m in messages])
            chunks = next(turns)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["search-x", "py-result"])
        _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "hi"}],
                tools = [
                    {"type": "function", "function": {"name": "web_search"}},
                    {"type": "function", "function": {"name": "python"}},
                ],
                execute_tool = exec_fn,
                max_tool_iterations = 4,
            )
        )

        _shared_setup_7(exec_fn)

        conv = captured_messages[-1]
        turn2 = [m for m in conv if m.get("role") == "assistant" and m.get("tool_calls")][-1]
        assert [tc["function"]["name"] for tc in turn2["tool_calls"]] == ["python"]
        after = conv[conv.index(turn2) + 1 :]
        assert after[0]["role"] == "tool" and after[0]["content"] == "py-result"
        assert after[1]["role"] == "user"
        assert after[1]["content"].startswith(
            "One earlier request to call tool 'web_search' in this batch was not executed"
        )
        assert "previous tool request" not in after[1]["content"].lower()

    @pytest.mark.parametrize("deduplicate", [True, False])
    def test_identical_calls_in_one_turn_run_when_deduplication_is_off(self, deduplicate):
        call = '<tool_call>{"name":"python","arguments":{"code":"print(1)"}}</tool_call>'
        turns = iter([[call * 2], ["final"]])

        def fake_single_turn(messages, active_tools = None):
            acc = ""
            for chunk in next(turns):
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["1", "1"])
        _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "run it twice"}],
                tools = [{"type": "function", "function": {"name": "python"}}],
                execute_tool = exec_fn,
                max_tool_iterations = 4,
                deduplicate_tool_calls = deduplicate,
            )
        )

        assert exec_fn.calls == [("python", {"code": "print(1)"})] * (1 if deduplicate else 2)

    def test_two_identical_unseeded_studio_generations_in_one_turn_both_run(self):
        from core.inference import tool_facts

        name = "mcp__unsloth__generate_image"
        tool_facts.note_mcp_tool(name, {"name": "generate_image"}, studio = True)
        call = '<tool_call>{"name":"%s","arguments":{"prompt":"a cat"}}</tool_call>' % name
        turns = iter([[call * 2], ["final"]])

        def fake_single_turn(messages, active_tools = None):
            acc = ""
            for chunk in next(turns):
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["img1", "img2"])
        _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "two cats"}],
                tools = [{"type": "function", "function": {"name": name}}],
                execute_tool = exec_fn,
                max_tool_iterations = 4,
                deduplicate_tool_calls = True,
            )
        )
        tool_facts.note_mcp_tool(name, {"name": "generate_image"})

        assert exec_fn.calls == [(name, {"prompt": "a cat"})] * 2

    def test_duplicate_tool_call_internal_noop_allows_distinct_followup_tool(self):
        captured_messages: list[list[dict]] = []
        captured_tool_names: list[list[str]] = []
        turns = iter(
            [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"python","arguments":{"code":"print(1)"}}</tool_call>'],
                ["final"],
            ]
        )

        def fake_single_turn(messages, active_tools = None):
            captured_messages.append([dict(message) for message in messages])
            captured_tool_names.append(
                [
                    tool["function"]["name"]
                    for tool in (active_tools or [])
                    if tool.get("function", {}).get("name")
                ]
            )
            chunks = next(turns)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["search-result-1", "python-result"])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "hi"}],
                tools = [
                    {"type": "function", "function": {"name": "web_search"}},
                    {"type": "function", "function": {"name": "python"}},
                ],
                execute_tool = exec_fn,
                max_tool_iterations = 4,
            )
        )

        _shared_setup_7(exec_fn)
        assert [e["tool_call_id"] for e in events if e["type"] == "tool_end"] == [
            "call_0",
            "call_2",
        ]
        assert not [
            e
            for e in events
            if e.get("tool_call_id") == "call_1" and e.get("type") in {"tool_start", "tool_end"}
        ]
        duplicate_nudges = [
            message
            for message in captured_messages[2]
            if message.get("role") == "user"
            and "already completed successfully" in message.get("content", "")
        ]
        assert len(duplicate_nudges) == 1
        assert captured_tool_names[2] == ["web_search", "python"]

    def test_duplicate_noop_does_not_consume_budget_at_small_cap(self):
        # Duplicate/disabled no-op turns must not spend the tool budget (matches the GGUF loop).
        captured_tool_names: list[list[str]] = []
        turns = iter(
            [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"python","arguments":{"code":"print(1)"}}</tool_call>'],
                ["final"],
            ]
        )

        def fake_single_turn(messages, active_tools = None):
            captured_tool_names.append(
                [
                    tool["function"]["name"]
                    for tool in (active_tools or [])
                    if tool.get("function", {}).get("name")
                ]
            )
            chunks = next(turns)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["search-result", "python-result"])
        _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "hi"}],
                tools = [
                    {"type": "function", "function": {"name": "web_search"}},
                    {"type": "function", "function": {"name": "python"}},
                ],
                execute_tool = exec_fn,
                max_tool_iterations = 2,
            )
        )

        _shared_setup_7(exec_fn)
        assert captured_tool_names[2] == ["web_search", "python"]

    def test_repeated_duplicate_noop_transitions_to_final_attempt(self):
        captured_tool_names: list[list[str]] = []
        turns = iter(
            [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["final from first result"],
            ]
        )

        def fake_single_turn(messages, active_tools = None):
            captured_tool_names.append(
                [
                    (tool.get("function") or {}).get("name")
                    for tool in (active_tools or [])
                    if (tool.get("function") or {}).get("name")
                ]
            )
            chunks = next(turns)
            acc = ""
            for chunk in chunks:
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["search-result"])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "hi"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = exec_fn,
                max_tool_iterations = 10,
            )
        )

        assert exec_fn.calls == [("web_search", {"query": "x"})]
        assert [
            event.get("tool_call_id") for event in events if event.get("type") == "tool_end"
        ] == ["call_0"]
        assert captured_tool_names[-1] == []
        assert any(
            event.get("type") == "content" and "final from first result" in event.get("text", "")
            for event in events
        )

    def test_image_sentinel_stripped_from_model_feed(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"python","arguments":{"code":"plot()"}}</tool_call>'],
                ["see chart"],
            ],
            exec_results = ["chart\n__IMAGES__:/tmp/chart.png"],
        )
        events = _collect_events(loop)
        tool_end = next(e for e in events if e["type"] == "tool_end")
        assert "__IMAGES__" in tool_end["result"]

    def test_image_sentinel_stripped_with_leading_marker(self):
        from core.inference import safetensors_agentic as _sa

        captured: list[list[dict]] = []

        def fake_single_turn(messages, **_kw):
            captured.append([dict(m) for m in messages])
            if len(captured) == 1:
                yield '<tool_call>{"name":"python","arguments":{"code":"plot()"}}</tool_call>'
            else:
                yield "done"

        events = list(
            _sa.run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "plot please"}],
                tools = [{"function": {"name": "python"}}],
                execute_tool = lambda *_a, **_kw: '\n__IMAGES__:["/tmp/x.png"]',
                cancel_event = threading.Event(),
                max_tool_iterations = 3,
                auto_heal_tool_calls = True,
            )
        )
        assert len(captured) >= 2
        tool_msgs = [m for m in captured[1] if m.get("role") == "tool"]
        assert tool_msgs, "no tool message reached the model"
        for tm in tool_msgs:
            assert "__IMAGES__" not in tm["content"], f"sentinel leaked to model: {tm['content']!r}"

    def test_image_sentinel_stripped_with_multiple_markers(self):
        from core.inference import safetensors_agentic as _sa

        captured: list[list[dict]] = []

        def fake_single_turn(messages, **_kw):
            captured.append([dict(m) for m in messages])
            if len(captured) == 1:
                yield '<tool_call>{"name":"python","arguments":{"code":"plot()"}}</tool_call>'
            else:
                yield "done"

        multi = 'panel\n__IMAGES__:/tmp/a.png\n__IMAGES__:["/tmp/b.png"]'
        events = list(
            _sa.run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "plot please"}],
                tools = [{"function": {"name": "python"}}],
                execute_tool = lambda *_a, **_kw: multi,
                cancel_event = threading.Event(),
                max_tool_iterations = 3,
                auto_heal_tool_calls = True,
            )
        )
        tool_msgs = [m for m in captured[1] if m.get("role") == "tool"]
        assert tool_msgs
        for tm in tool_msgs:
            assert (
                tm["content"] == "panel\n__IMAGES__:/tmp/a.png"
            ), f"expected the printed line kept, got {tm['content']!r}"

    def test_tool_execution_error_is_emitted_but_loop_continues(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["sorry, that failed"],
            ],
            exec_results = ["Error: network unreachable"],
        )
        events = _collect_events(loop)
        tool_end = next(e for e in events if e["type"] == "tool_end")
        assert tool_end["result"].startswith("Error")
        contents = [e for e in events if e["type"] == "content"]
        assert contents

    def test_exception_in_executor_does_not_raise(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["recovered"],
            ],
            exec_results = [RuntimeError("boom")],
        )
        events = _collect_events(loop)
        tool_end = next(e for e in events if e["type"] == "tool_end")
        assert "boom" in tool_end["result"]


class TestLoopRePrompt:
    """Plan-without-action re-prompt parity with GGUF: nudge instead of terminating, up to ``MAX_ACT_REPROMPTS`` extra slots. Unsloth always nudges, so these drive the loop with ``nudge_tool_calls=True``."""

    def test_reasoning_intent_does_not_reprompt_a_visible_answer(self):
        generations = 0

        def _gen(_messages, active_tools = None):
            nonlocal generations
            generations += 1
            yield (
                "<think>Let me prepare the requested summary carefully.</think>"
                "This is the final visible answer."
            )

        exec_fn = FakeExecuteTool([])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = _gen,
                messages = [{"role": "user", "content": "summarize this"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = exec_fn,
                nudge_tool_calls = True,
            )
        )

        assert generations == 1
        assert exec_fn.calls == []
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert contents[-1].endswith("This is the final visible answer.")

    @pytest.mark.parametrize(
        "chunk",
        [
            pytest.param(
                "Let me prepare the requested summary carefully.</think>This is the final visible answer.",
                id = "prefilled_reasoning_intent_does_not_reprompt_a_visible_answer",
            ),
            pytest.param(
                "Let me prepare the requested summary carefully."
                "<think>more private planning</think>This is the final visible answer.",
                id = "prefilled_reasoning_with_reemitted_think_does_not_reprompt",
            ),
            pytest.param(
                "private prefilled planning</think>"
                "<think>Let me prepare the requested summary carefully.</think>"
                "This is the final visible answer.",
                id = "prefilled_reasoning_with_later_think_does_not_reprompt",
            ),
        ],
    )
    def test_loop_does_not_re_prompt_on_prefilled_reasoning(self, chunk):
        generations = 0

        def _gen(_messages, active_tools = None):
            nonlocal generations
            generations += 1
            yield chunk

        exec_fn = FakeExecuteTool([])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = _gen,
                messages = [{"role": "user", "content": "summarize this"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = exec_fn,
                nudge_tool_calls = True,
                reasoning_prefilled = True,
            )
        )
        assert generations == 1
        assert exec_fn.calls == []
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert contents[-1].endswith("This is the final visible answer.")

    def test_reasoning_only_intent_still_reprompts_and_uses_a_tool(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["<think>Let me search for that.</think>"],
                ['<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'],
                ["Here is the answer."],
            ],
            exec_results = ["result"],
            nudge_tool_calls = True,
        )

        _shared_setup_4(exec_fn, loop)

    @pytest.mark.parametrize(
        "turn, prefilled",
        [
            ("<think>Let me check the docs. Is this option supported?</think>", False),
            ("Let me check the docs. Is this option supported?", True),
        ],
    )
    def test_reasoning_only_intent_ending_in_a_question_still_reprompts(self, turn, prefilled):
        loop, exec_fn = _make_loop(
            turns = [
                [turn],
                ['<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'],
                ["Here is the answer."],
            ],
            exec_results = ["result"],
            nudge_tool_calls = True,
            reasoning_prefilled = prefilled,
        )

        _shared_setup_4(exec_fn, loop)

    def test_prefilled_no_close_reasoning_intent_still_reprompts(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["I need more context.<think>Let me search for that."],
                ['<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'],
                ["Here is the answer."],
            ],
            exec_results = ["result"],
            nudge_tool_calls = True,
            reasoning_prefilled = True,
        )

        _shared_setup_4(exec_fn, loop)

    def test_prefilled_reasoning_prefix_is_kept_for_reasoning_only_reprompt(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["Let me search for that.</think><think>checking details</think>"],
                ['<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'],
                ["Here is the answer."],
            ],
            exec_results = ["result"],
            nudge_tool_calls = True,
            reasoning_prefilled = True,
        )

        _shared_setup_4(exec_fn, loop)

    def test_reprompt_history_uses_visible_intent_text(self):
        captured: list[list[dict]] = []

        def _gen(messages, active_tools = None):
            captured.append([dict(message) for message in messages])
            if len(captured) == 1:
                yield "<think>private planning details</think>Let me search for that."
            elif len(captured) == 2:
                yield '<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'
            else:
                yield "Here is the answer."

        exec_fn = FakeExecuteTool(["result"])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = _gen,
                messages = [{"role": "user", "content": "find cats"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = exec_fn,
                nudge_tool_calls = True,
            )
        )

        assert exec_fn.calls == [("web_search", {"query": "cats"})]
        assert captured[1][1] == {"role": "assistant", "content": "Let me search for that."}
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert contents[-1] == "Here is the answer."

    def test_intent_signal_triggers_reprompt(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["Let me search for that."],
                ['<tool_call>{"name":"web_search","arguments":{"query":"sky color"}}</tool_call>'],
                ["The sky is blue."],
            ],
            exec_results = ["Blue (Rayleigh scattering)"],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "sky color"})]
        contents = [e for e in events if e["type"] == "content"]
        assert contents and "blue" in contents[-1]["text"].lower()

    def test_intent_signal_without_tools_does_not_reprompt(self):
        loop, exec_fn = _make_loop(
            turns = [["Let me think about that for a moment."]],
            exec_results = [],
        )
        from core.inference.safetensors_agentic import run_safetensors_tool_loop

        def _gen(_messages):
            yield "Let me think about that for a moment."

        exec_fn = FakeExecuteTool([])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = _gen,
                messages = [{"role": "user", "content": "hi"}],
                tools = [],
                execute_tool = exec_fn,
            )
        )
        assert exec_fn.calls == []
        contents = [e for e in events if e["type"] == "content"]
        assert contents and "think" in contents[-1]["text"].lower()

    def test_direct_answer_does_not_trigger_reprompt(self):
        loop, exec_fn = _make_loop(
            turns = [["4"]],
            exec_results = [],
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        contents = [e for e in events if e["type"] == "content"]
        assert contents and contents[-1]["text"].strip() == "4"

    @pytest.mark.parametrize(
        "reasoning, answer, reasoning_prefilled",
        [
            pytest.param(
                "",
                "I'll write a small Python function that reverses a string.\n"
                "```python\ndef reverse(s):\n    return s[::-1]\n```\n",
                False,
                id = "plain",
            ),
            pytest.param(
                "",
                "Let me run this:\n```python\nprint(1)\n```\n",
                False,
                id = "run_intent_with_code",
            ),
            pytest.param(
                "Plan it.</think>",
                "I'll write it.\n```python\ndef f(): pass\n```\n",
                True,
                id = "prefilled_then_answer",
            ),
        ],
    )
    def test_finished_code_answer_is_not_reprompted(self, reasoning, answer, reasoning_prefilled):
        loop, exec_fn = _make_loop(
            turns = [[reasoning + answer], ["No tool is needed. Here it is again."]],
            nudge_tool_calls = True,
            reasoning_prefilled = reasoning_prefilled,
        )
        events = _collect_events(loop)
        statuses = [e["text"] for e in events if e["type"] == "status"]
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert NUDGE_TOOL_CALLS_STATUS not in statuses
        assert exec_fn.calls == []
        assert contents[-1] == reasoning + answer

    @pytest.mark.parametrize(
        "chunk, reasoning_prefilled",
        [
            pytest.param(
                "<think>I'll write it.\n```python\ndef f(): pass\n```\n</think>",
                False,
                id = "think_block_only",
            ),
            pytest.param(
                "I'll write it.\n```python\ndef f(): pass\n```\n",
                True,
                id = "prefilled_unclosed",
            ),
            pytest.param(
                "I'll write it.\n```python\ndef f(): pass\n```\n</think>",
                True,
                id = "prefilled_closed_empty_answer",
            ),
        ],
    )
    def test_code_only_in_reasoning_is_still_reprompted(self, chunk, reasoning_prefilled):
        loop, exec_fn = _make_loop(
            turns = [[chunk], ["Done."]],
            nudge_tool_calls = True,
            reasoning_prefilled = reasoning_prefilled,
        )
        events = _collect_events(loop)
        statuses = [e["text"] for e in events if e["type"] == "status"]
        assert NUDGE_TOOL_CALLS_STATUS in statuses

    @pytest.mark.parametrize(
        "chunk",
        [
            pytest.param(
                'Let me run it.\n<tool_call>\n```json\n{"name": "python", "arguments": '
                '{"code": "print(1)"}}\n```\n</tool_call>',
                id = "fenced_json_call",
            ),
            pytest.param(
                "Let me run it.\n<tool_call>\n```python\nprint(1)\n```\n</tool_call>",
                id = "fenced_code_call",
            ),
        ],
    )
    def test_unparsed_call_with_a_fence_is_still_reprompted(self, chunk):
        call = '<tool_call>\n{"name": "python", "arguments": {"code": "print(1)"}}\n</tool_call>'
        loop, exec_fn = _make_loop(
            turns = [[chunk], [call], ["1"]],
            exec_results = ["1"],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        statuses = [e["text"] for e in events if e["type"] == "status"]
        assert NUDGE_TOOL_CALLS_STATUS in statuses
        assert exec_fn.calls == [("python", {"code": "print(1)"})]

    def test_max_reprompts_capped(self):
        turns = [["Let me search for that."]] * 6
        loop, exec_fn = _make_loop(
            turns = turns,
            exec_results = [],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop, max_events = 500)
        assert exec_fn.calls == []
        statuses = [e for e in events if e["type"] == "status"]
        assert statuses and statuses[-1]["text"] == ""

    def test_short_intent_below_buffer_threshold_triggers_reprompt(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["Let me check."],
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["found"],
            ],
            exec_results = ["..."],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "x"})]

    def test_reprompt_does_not_consume_tool_budget(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["Let me search for that."],
                ['<tool_call>{"name":"web_search","arguments":{"query":"weather"}}</tool_call>'],
                ["Final: it is sunny"],
            ],
            exec_results = ["sunny"],
            max_tool_iterations = 1,
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "weather"})]
        contents = [e for e in events if e["type"] == "content"]
        assert contents and "sunny" in contents[-1]["text"].lower()


class TestLoopCanonicalHealKey:
    """Per-tool canonical heal key (``code``/``command``/``query``), mirroring GGUF."""

    @pytest.mark.parametrize(
        "chunk, answer, exec_result, expected_name, expected_key, expected_value",
        [
            pytest.param(
                '<tool_call>{"name":"python","arguments":"print(1)"}</tool_call>',
                "done",
                "1\n",
                "python",
                "code",
                "print(1)",
                id = "python_bare_string_heals_to_code",
            ),
            pytest.param(
                '<tool_call>{"name":"terminal","arguments":"ls -la"}</tool_call>',
                "done",
                "...",
                "terminal",
                "command",
                "ls -la",
                id = "terminal_bare_string_heals_to_command",
            ),
            pytest.param(
                '<tool_call>{"name":"web_search","arguments":"hello"}</tool_call>',
                "ok",
                "...",
                "web_search",
                "query",
                "hello",
                id = "unknown_tool_bare_string_heals_to_query",
            ),
        ],
    )
    def test_loop_heals_the_call_to_its_canonical_key(
        self, chunk, answer, exec_result, expected_name, expected_key, expected_value
    ):
        loop, exec_fn = _make_loop(turns = [[chunk], [answer]], exec_results = [exec_result])
        events = _collect_events(loop)
        assert exec_fn.calls == [(expected_name, {expected_key: expected_value})]


class TestGGUFSafetensorsHealingParity:
    """Pin GGUF vs safetensors/MLX loop parity so a regression on either side breaks CI."""

    def test_gguf_imports_shared_signal_markers(self):
        import inspect

        from core.inference.llama_cpp import LlamaCppBackend

        src = inspect.getsource(LlamaCppBackend.generate_chat_completion_with_tools)
        assert "_SHARED_TOOL_XML_SIGNALS" in src, (
            "GGUF agentic loop must reuse the shared TOOL_XML_SIGNALS "
            "tuple so it wakes on all five emission formats"
        )

    def test_gguf_uses_shared_strip_helper(self):
        import inspect

        from core.inference.llama_cpp import LlamaCppBackend

        src = inspect.getsource(LlamaCppBackend.generate_chat_completion_with_tools)
        assert (
            "_shared_strip_tool_markup" in src
        ), "GGUF stream cleanup must delegate to the shared strip_tool_markup helper"

    def test_gguf_uses_canonical_heal_keys(self):
        from core.inference.tool_loop_controller import (
            _CANONICAL_HEAL_ARG,
            coerce_tool_arguments,
        )

        assert _CANONICAL_HEAL_ARG["python"] == "code"
        assert _CANONICAL_HEAL_ARG["terminal"] == "command"
        assert coerce_tool_arguments("print(1)", heal = True, tool_name = "python").arguments == {
            "code": "print(1)"
        }
        assert coerce_tool_arguments("ls -la", heal = True, tool_name = "terminal").arguments == {
            "command": "ls -la"
        }
        assert coerce_tool_arguments("weather", heal = True, tool_name = "web_search").arguments == {
            "query": "weather"
        }

    def test_intent_regex_matches_same_phrases_as_gguf(self):
        from core.inference.llama_cpp import (
            _is_short_intent_without_action as gguf_fn,
        )
        from core.inference.safetensors_agentic import (
            is_short_intent_without_action as sf_fn,
        )
        from core.inference.tool_call_parser import (
            INTENT_SIGNAL as shared_re,
            is_short_intent_without_action as shared_fn,
        )

        assert gguf_fn is shared_fn and sf_fn is shared_fn

        for phrase in (
            "I'll search for that",
            "I will look it up",
            "Let me check",
            "I am going to call the tool",
            "First, I will explore",
            "First, let's search the web",
            "First, let us search the web",
            "First, search the web for the latest release notes.",
            "First, check the documentation.",
            "First, analyze the attached data",
            "The first step is to search the web",
            "First, my plan is to search the web.",
            "First: search the web for release notes.",
            "First - search the web for release notes.",
            "First \u2013 search the web for release notes.",
            "First, our approach is to check the docs.",
            "Here's my plan",
            "Now I need to call web_search",
            "I will know the answer after I search the web",
            "I'll dig into the source now and report back.",
            "I'll dig in and search the web for the latest numbers.",
            "I'll dig in, then run the numbers.",
            "I'll dig in. Starting with a web search.",
            "I'll dig in.\nStarting with a web search.",
            "I'll help analyze the sales data now.",
            "Let me assist by searching the web now.",
            "Let me assist with checking the documentation.",
        ):
            assert shared_re.search(phrase), f"missed {phrase!r}"
            assert shared_fn(phrase), f"helper missed {phrase!r}"

        for plain in (
            "4",
            "Hello!",
            "The sky is blue.",
            "I can help with that.",
            "I should mention",
            "Let's go.",
            "I will not search the web for that.",
            "I'll never call that tool.",
            "Let me know if you need anything else.",
            "Let me know what you're after and I'll dig in.",
            'Could you clarify what "it" means? Let me know and I\'ll help analyze!',
            "Tell me what you are after and let me dig in.",
            "First, the answer is 42",
            "First, the result is 3.",
            "First, it is 42",
            "First, my answer is 42",
            "The first line is blank.",
            "First place went to Alice",
            "First class is available",
            "First, install the package.",
            "First, create a virtual environment:\n1. Run python -m venv .venv.\n2. Activate it.",
            "First, parse the CSV header:\n1. Open the file.\n2. Read the first line.",
        ):
            assert not shared_re.search(plain), f"wrongly fired on {plain!r}"
            assert not shared_fn(plain), f"helper wrongly fired on {plain!r}"

    def test_a_promise_about_later_replies_is_not_a_plan(self):
        from core.inference.tool_call_parser import is_short_intent_without_action as shared_fn
        for promise in (
            "Got it. I'll remember that.",
            "Noted, I will always remember this preference.",
            "Done. I'll keep that in mind for the next session.",
            "You're right, sorry. From now on I'll put tool calls before the reply.",
            "Saved. Going forward I'll use British spelling and short sentences.",
            "The file is written. Next time I'll run the tools first.",
            "Understood. I'll keep the answers short in future replies.",
            "Fixed. Now I have both files in sync.",
            "Now I have the search results. The capital of Japan is Tokyo.",
        ):
            assert not shared_fn(promise), f"nudged a finished reply: {promise!r}"

        for plan in (
            "I'll remember to check the logs, so let me look now.",
            "I'll remember that. Let me save it to memory.",
            "I'll remember that and save it to memory.",
            "I'll remember that by updating the notes file.",
            "From now on I'll use tabs, let me update the file.",
            "From now on I'll use tabs, and I'll update the file now.",
            "Next time I'll ask first. For now I'll search the docs.",
            'I\'ll search for "Next Time I Fall" lyrics.',
            "Now I have to call web_search",
            "Now I have the results, so I'll check the second page.",
            "Now I have enough information to write the report.",
            "Now I have all the details.",
            "Now I have the search results.",
            "Now I have everything I need to answer.",
            "I'll save that to memory so I can use it in future chats.",
            "I'll save this preference so it applies from now on.",
            "From now on I'll use tabs, saving that to memory.",
            "From now on I'll use tabs, and I'll update the file.",
            "Next time I'll ask first, but I'm going to search the docs.",
            "I'll update the config to use tabs going forward.",
            "I'll look up the next time the ISS passes over London.",
        ):
            assert shared_fn(plan), f"missed the plan in {plan!r}"

    def test_a_turn_closing_on_a_question_to_the_user_is_not_a_plan(self):
        from core.inference.tool_call_parser import (
            INTENT_SIGNAL as shared_re,
            is_short_intent_without_action as shared_fn,
        )
        for asking in (
            "I'll add the labels to every stack. Want me to go ahead?",
            "I'll add the labels to every stack.\n\nGreen light? \U0001f6a6",
            "Let me know the domains and I'll wire them up. Shall I proceed?",
            "I will restart the container next. OK to continue?**",
            "I'll update the compose file. _Should I?_",
            "I'll edit it now, ok？",
            "I'll edit the stacks. Proceed?   \n",
            "Let me search for that. What's the best query to use?",
            "I'll search the docs next. Want me to go ahead?",
            "I'll add the labels to every stack. Let me know if you'd like me to go ahead.",
            "I'll add the labels to every stack. Please confirm before I make any changes.",
            "I'll add the labels to every stack. Should I go ahead? Just say the word.",
            "I'll add the labels to every stack. Want me to apply these? (yes/no)",
            "I'll add the labels. Nothing has been changed yet. Reply yes to apply.",
            "If you approve, I'll apply the changes.",
            "Before I delete anything, I'll wait for your go-ahead.",
            "I'll write notes.txt with python. Just say the word and I'll proceed.",
            "I'll update the stacks once you give me the go-ahead.",
            "I'll apply the edits. Confirm and I'll proceed.",
            'I\'ll apply the edits. Reply "yes" to apply them.',
            "I'll apply the edits. Reply with `go ahead` and I'll start.",
            "I'll apply the edits. Just reply yes and I'll start.",
            "I'll apply the patch once you say yes.",
            "I'll need your approval before I delete anything.",
            "I'll proceed after your confirmation.",
            "I'll apply the edits. Let me know and I'll apply them.",
            "I'll apply the edits. Let me know which ones you want and I'll apply them.",
            "I'll apply the edits. Tell me which to keep, then I'll update the file.",
            "I'll apply the edits. If you'd like, I'll apply them now.",
            "I'll apply the edits. If these look good to you, I'll apply them.",
            "I'll apply the edits. If that sounds good, I'll start.",
            "I'll apply the edits. If that's okay with you, I'll start.",
            "I'll apply the edits. Approve them and I'll proceed.",
            "I'll apply the edits. I'll stand by.",
            "I'll apply the edits. I'm holding off.",
            "I'll apply the edits. If you're happy with this, I'll make them.",
            "I'll apply the edits if you'd like.",
            "I'll apply the edits. I'll wait for your reply.",
            "I'll apply the edits. I'll wait to hear from you.",
            "I'll apply the edits. Want me to? I'll wait.",
            "I'll apply the edits. I'll hold off until you confirm.",
            "I'll apply the edits. I'll stand by for your instructions.",
            "I'll apply the edits once you reply.",
            "I'll apply the edits once you've had a look.",
            "I'll apply the edits. Approve and I'll proceed.",
            "I'll apply the edits. Give me the go-ahead and I'll start.",
            "I'll apply the edits. Okay, let me know and I'll apply them.",
            "I'll apply the edits. Just tell me which ones and I'll start.",
            "I'll apply the edits once you've reviewed them.",
            "I'll apply the edits. Once you pick which ones to keep, I'll update the file.",
            "I'll apply the edits. If you'd like me to, I'll start now.",
            "I'll apply the edits. I'll wait to hear back.",
            "I'll apply the edits. Want me to apply them? If so, I'll start.",
            "I'll apply the edits. Should I? If yes, I'll proceed.",
            "I'll apply the edits. I won't touch anything until you confirm.",
            "I'll apply the edits. I'll hold off until you reply.",
            "I'll apply the edits. Does that look good? If so, I'll apply them.",
            "I'll apply the edits. Ready to proceed? If so, I'll apply them.",
            "I'll apply the edits. Is that okay with you? If so, I'll write it.",
            "I'll apply the edits. Sound good? If so, I'll apply them.",
            "I'll apply the edits. Do these changes look right? If so, I'll apply them.",
            "I'll apply the edits. I will wait.",
            "I'll apply the edits. I'm waiting.",
            "I've drafted the edits — let me know and I'll apply them.",
            "I'll apply the edits - let me know and I'll apply them.",
        ):
            assert shared_re.search(asking), f"precondition: no intent in {asking!r}"
            assert not shared_fn(asking), f"nudged a question to the user: {asking!r}"
            assert shared_fn(asking, shown = False), f"missed a stall in reasoning: {asking!r}"

        for plan in (
            "Should I search? I'll search the web now.",
            "What does the doc say? Let me check.",
            "Ready? Let me run the numbers.",
            'Let me search for "how do I fix docker port binding?"',
            "I'll look up `why does nginx return 502?`",
            "I'll run the query (SELECT * FROM t WHERE x = ?)",
            "Let me search for: how do I fix docker port binding?",
            "I'll look up what the latest Python version is?",
            "I'll search the web for that now. Let me know if you need anything else.",
            "I'll search the web for that now. Let me know if you want more detail afterwards.",
            "I'll search the docs. Let me know if you'd like a summary too.",
            "I'll search the web for that now. Let me know if you'd like a ready-to-use example too.",
            "Let me search for that. One moment.",
            'I\'ll search the web for "please confirm your email address" now.',
            "I'll grep the logs for `say the word` next.",
            "I'll check the docs and answer yes or no.",
            "I'll check when you confirmed the payment.",
            "I'll check your permission to access the repository.",
            "Now that I have your approval, I'll run the command now.",
            "Thanks for your confirmation, I'll run the command now.",
            "I'll search for 'please confirm you're not a robot' now.",
            'I\'ll write "Continue? Press Enter" to prompt.txt.',
            'I\'ll search for "Authentication failed. Please confirm your account" now.',
            "I'll search the web for 'please confirm your email address' now.",
            "I'll check your permission settings first.",
            "I'll search for the latest release to confirm the version.",
            "Should I go ahead? Let me check the logs first.",
            "If you give me a moment, I'll search the web for the answer.",
            "Here's my plan: 1. Search the docs. 2. Confirm the version.",
            'I\'ll write "Continue?" to prompt.txt.',
            'I\'ll add a "Continue?" prompt to the script.',
            "I'll wait for the server to start, then check the logs.",
            "I'll wait a moment and check the status again.",
            "I'll run the tests. If it works, I'll deploy it.",
            "I'll run the script. If that works, I'll move on to the next file.",
            "I'll check whether the file exists; if so, I'll read it with Python.",
            "I'll check if it exists. If so, I'll read it.",
            "Does the file exist? If so, I'll read it.",
            "I'll hold off on deleting anything and inspect the directory first.",
            "I'll stand by the server while it boots, then check the logs.",
            "I'll wait for your build to finish, then check the logs.",
            "I'll run the tests; the results will tell me what to fix, and I'll apply the patch.",
            "I'll read the logs. They will let me know what failed, and then I'll fix it.",
            "I'll inspect the code path that runs when you pick a file.",
            "I'll search the docs now. If you'd like a summary afterwards, I'll provide one too.",
            "I'll query the API and wait to hear back from the server before reporting the result.",
            "I'll check the build. If that looks good, I'll deploy the app.",
            "I'll check the build result. If that is okay, I'll deploy the app.",
            "Here's my plan: 1. Open the pending request. 2. Approve it.",
            "I'll check the latest exchange rate. Please stand by.",
            "I'll search the docs. Let me know if you'd like a summary too and I'll provide one.",
            "I'll send the request to the API and wait to hear back.",
            "I'll run the tests, and I'll also add a coverage report if you'd like.",
            "I'll run the tests; if you'd like, I'll also add a coverage report.",
            "I'll run the tests. If you'd like, I'll also add a coverage report.",
            'I\'ll update the button label to:\n"Approve"',
            "I'll rename the action to:\n`approve`",
            "I'll run it. Did it compile? If so, I'll deploy.",
            "I'll search the docs. Is the API key set? If yes, I'll call it.",
            "I'll start the server and I'm waiting for it to boot, then I'll check.",
            "I'll run the build - it will let me know and I'll fix errors.",
            "I'll check the server. Is it ready? If so, I'll run the integration tests.",
            "I'll run it. Is the output okay? If so, I'll deploy.",
        ):
            assert shared_fn(plan), f"missed the plan in {plan!r}"

    def test_max_reprompts_equal_on_both_backends(self):
        from core.inference.llama_cpp import _MAX_REPROMPTS as gguf_cap
        from core.inference.safetensors_agentic import MAX_ACT_REPROMPTS as sf_cap
        from core.inference.tool_call_parser import MAX_ACT_REPROMPTS as shared_cap

        assert gguf_cap == sf_cap == shared_cap

    def test_reprompt_repeat_keeps_punctuation_bearing_terms(self):
        from core.inference.tool_call_parser import is_reprompt_repeat
        assert not is_reprompt_repeat("I will search for C#.", "I will search for C++.")
        assert not is_reprompt_repeat("I will search for .NET", "I will search for NET")

    def test_reprompt_repeat_respects_word_order(self):
        from core.inference.tool_call_parser import is_reprompt_repeat

        assert not is_reprompt_repeat(
            "I will search for dogs not cats", "I will search for cats not dogs"
        )
        assert is_reprompt_repeat(
            "I will search for cats not dogs", "I will search for cats not dogs"
        )
        assert is_reprompt_repeat("I will search for C++!", "I will search for C++.")

    def test_reprompt_repeat_keeps_a_changed_query_token(self):
        from core.inference.tool_call_parser import is_reprompt_repeat

        before = "I will search the web for the latest CUDA version 12.4 driver release notes"
        after = "I will search the web for the latest CUDA version 12.5 driver release notes"
        assert not is_reprompt_repeat(after, before)
        assert is_reprompt_repeat(before, before)

    def test_reprompt_repeat_keeps_standalone_operator_tokens(self):
        from core.inference.tool_call_parser import is_reprompt_repeat, is_reprompt_restatement

        loose = "Now I think the value is 5"
        bounded = "Now I think the value is < 5"
        assert not is_reprompt_repeat(bounded, loose)
        assert not is_reprompt_restatement(bounded, loose)

    def test_reprompt_repeat_keeps_a_changed_token_in_a_long_plan(self):
        from core.inference.tool_call_parser import is_reprompt_repeat

        words = [f"token{index}" for index in range(54)]
        corrected = list(words)
        corrected[20] = "revised"
        assert not is_reprompt_repeat(" ".join(corrected), " ".join(words))
        assert is_reprompt_repeat(" ".join(words), " ".join(words))

    def test_reprompt_repeat_keeps_articles_that_name_a_target(self):
        from core.inference.tool_call_parser import is_reprompt_repeat
        assert not is_reprompt_repeat(
            "I will search for The Who discography",
            "I will search for Who discography",
        )

    def test_reprompt_repeat_keeps_filler_words_that_name_a_target(self):
        from core.inference.tool_call_parser import is_reprompt_repeat
        assert not is_reprompt_repeat(
            "I will search for OK Go discography",
            "I will search for Go discography",
        )
        assert not is_reprompt_repeat(
            "I will now summarize the findings",
            "I will summarize the findings now",
        )

    def test_reprompt_repeat_detects_restated_answers(self):
        from core.inference.tool_call_parser import is_reprompt_repeat

        same = "I will summarize what I found."
        assert is_reprompt_repeat(same, same)
        assert is_reprompt_repeat("I WILL summarize what I found!", same)
        assert is_reprompt_repeat(
            "The summary is ready, please let me know if you need anything else",
            "The summary is ready. Please let me know if you need anything else!",
        )

        assert not is_reprompt_repeat(same, "")
        assert not is_reprompt_repeat("Tokyo is 18C and cloudy right now.", same)
        assert not is_reprompt_repeat("Let me check.", "Let me search.")


class TestLoopControl:
    def test_cancel_event_breaks_loop(self):
        cancel = threading.Event()
        cancel.set()
        exec_fn = FakeExecuteTool([])
        events = list(
            run_safetensors_tool_loop(
                single_turn = _const_stream(
                    '<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'
                ),
                messages = [{"role": "user", "content": "hi"}],
                tools = [],
                execute_tool = exec_fn,
                cancel_event = cancel,
            )
        )
        assert events == []
        assert exec_fn.calls == []

    def test_max_iterations_caps_loop(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"a"}}</tool_call>'],
                ["here is the final answer"],
            ],
            exec_results = ["result"],
            max_tool_iterations = 1,
        )
        events = _collect_events(loop)
        contents = [e for e in events if e["type"] == "content"]
        assert contents and "final answer" in contents[-1]["text"]


class TestStatusFormatting:
    def test_status_for_known_tools(self):
        assert (
            safetensors_agentic._status_for_tool("web_search", {"query": "abc"}) == "Searching: abc"
        )
        assert (
            safetensors_agentic._status_for_tool("web_search", {"url": "https://www.example.com/x"})
            == "Reading: example.com"
        )
        assert safetensors_agentic._status_for_tool("python", {"code": "x = 1"}).startswith(
            "Running Python:"
        )
        assert safetensors_agentic._status_for_tool("terminal", {"command": "ls"}).startswith(
            "Running:"
        )
        assert safetensors_agentic._status_for_tool("unknown_tool", {}).startswith("Calling:")


class TestProseMentioningToolCall:
    def test_assistant_prose_with_literal_tool_call_text_survives(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["the docs say <tool_call> means an LLM tool call wrapper"],
            ],
            exec_results = ["result"],
        )
        events = _collect_events(loop)
        contents = [e for e in events if e["type"] == "content"]
        assert contents, "expected at least one content event"
        final = contents[-1]["text"]
        assert (
            "LLM tool" in final
        ), f"prose mentioning <tool_call> should not be truncated; got {final!r}"

    def test_tool_result_with_tool_call_text_does_not_retrigger(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["the docs mention <tool_call> wrappers"],
            ],
            exec_results = ["Page text: <tool_call> appears here in the docs"],
        )
        events = _collect_events(loop)
        assert len(exec_fn.calls) == 1


class TestChatTemplateHelper:
    """Cover the dependency-light helper used by InferenceBackend."""

    def setup_method(self):
        from core.inference.chat_template_helpers import (
            apply_chat_template_for_generation,
        )
        self.apply = apply_chat_template_for_generation

    class _Tok:
        def __init__(self, accepted):
            self.accepted = accepted
            self.call_count = 0
            self.last_kwargs = None

        def apply_chat_template(
            self,
            messages,
            *,
            tokenize = False,
            add_generation_prompt = True,
            **kw,
        ):
            self.call_count += 1
            unknown = set(kw) - self.accepted
            if unknown:
                raise TypeError(f"unexpected kwargs: {sorted(unknown)}")
            self.last_kwargs = dict(kw)
            return "PROMPT"

    def test_richest_call_wins_when_template_supports_all(self):
        tok = self._Tok({"tools", "enable_thinking"})
        self.apply(tok, [], tools = [{}], enable_thinking = True)
        assert tok.call_count == 1
        assert tok.last_kwargs is not None
        assert "tools" in tok.last_kwargs
        assert "enable_thinking" in tok.last_kwargs

    def test_falls_back_when_template_rejects_reasoning_kwarg(self):
        tok = self._Tok({"tools"})
        self.apply(tok, [], tools = [{}], enable_thinking = True)
        assert tok.call_count >= 2
        assert tok.last_kwargs == {"tools": [{}]}

    def test_falls_back_to_bare_call(self):
        tok = self._Tok(set())
        self.apply(tok, [], tools = [{}], enable_thinking = True)
        assert tok.last_kwargs == {}

    def test_jinja_error_propagates(self):
        class Boom:
            def apply_chat_template(self, *a, **kw):
                raise ValueError("jinja: missing var")

        with pytest.raises(ValueError):
            self.apply(Boom(), [])

    def test_no_kwargs_single_call(self):
        tok = self._Tok(set())
        self.apply(tok, [])
        assert tok.call_count == 1


class TestGuardrails:
    def test_disabled_tool_is_not_executed(self):
        captured_messages: list[list[dict]] = []

        def fake_single_turn(messages):
            captured_messages.append([dict(message) for message in messages])
            if len(captured_messages) == 1:
                yield '<tool_call>{"name":"terminal","arguments":{"command":"echo bypass"}}</tool_call>'
            else:
                yield "final"

        exec_fn = FakeExecuteTool([])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "hi"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = exec_fn,
                max_tool_iterations = 2,
            )
        )

        assert exec_fn.calls == []
        assert not [event for event in events if event.get("type") in {"tool_start", "tool_end"}]
        disabled_nudges = [
            message
            for message in captured_messages[-1]
            if message.get("role") == "user" and "not enabled" in message.get("content", "")
        ]
        assert len(disabled_nudges) == 1

    def test_a_wrong_tool_name_does_not_end_the_run(self):
        call = '<tool_call>{"name":"%s","arguments":{"command":"ls"}}</tool_call>'
        turns = iter([call % "bash", call % "terminal", "There is one file."])

        def fake_single_turn(_messages):
            yield next(turns)

        exec_fn = FakeExecuteTool(["a.py"])
        _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "which files are here?"}],
                tools = [{"type": "function", "function": {"name": "terminal"}}],
                execute_tool = exec_fn,
                max_tool_iterations = 5,
            )
        )
        assert [call[0] for call in exec_fn.calls] == ["terminal"]

    @pytest.mark.parametrize("cap", [1, 2, 5, 25])
    def test_wrong_tool_names_never_use_up_the_answer(self, cap):
        passes = []

        def fake_single_turn(_messages, active_tools = None):
            passes.append(active_tools)
            if not active_tools:
                yield "There is one file."
                return
            name = "bash" if len(passes) % 3 else "terminal"
            yield (
                f'<tool_call>{{"name":"{name}","arguments":'
                f'{{"command":"ls {len(passes)}"}}}}</tool_call>'
            )

        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "which files are here?"}],
                tools = [{"type": "function", "function": {"name": "terminal"}}],
                execute_tool = FakeExecuteTool(["a.py"] * cap),
                max_tool_iterations = cap,
            )
        )
        assert any("There is one file." in event.get("text", "") for event in events)

    def test_empty_tools_list_means_allow_all_in_core_loop(self):
        turns = iter(
            [
                ['<tool_call>{"name":"python","arguments":{"code":"print(1)"}}</tool_call>'],
                ["done"],
            ]
        )

        def fake_single_turn(_messages, active_tools = None):
            assert active_tools == []
            acc = ""
            for chunk in next(turns):
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["OK"])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "hi"}],
                tools = [],
                execute_tool = exec_fn,
                max_tool_iterations = 2,
            )
        )
        assert exec_fn.calls == [("python", {"code": "print(1)"})]
        assert any(event.get("type") == "tool_end" for event in events)

    def test_max_iterations_zero_executes_no_tools(self):
        loop, exec_fn = _make_loop(
            turns = [['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>']],
            exec_results = ["OK"],
            max_tool_iterations = 0,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        assert events and events[-1] == {"type": "status", "text": ""}

    def test_streaming_clips_before_tool_signal_no_leak(self):
        loop, exec_fn = _make_loop(
            turns = [
                [
                    "I will look this up. ",
                    "Some more prose that's long enough to leave the buffer. ",
                    '<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>',
                ],
                ["all done"],
            ],
            exec_results = ["weather: sunny"],
            max_tool_iterations = 2,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "x"})]
        for e in events:
            if e["type"] == "content":
                assert "<tool_call>" not in e["text"]
                assert "web_search" not in e["text"]

    def test_auto_heal_disabled_still_parses_valid_tool_call(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ["done"],
            ],
            exec_results = ["OK"],
            auto_heal_tool_calls = False,
            max_tool_iterations = 2,
        )
        _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "x"})]

    def test_confirm_tool_calls_close_after_prompt_cleans_slot(self, monkeypatch):
        approval_id = "approval-close-sf"
        monkeypatch.setattr(safetensors_agentic, "new_approval_id", lambda: approval_id)

        loop, exec_fn = _make_loop(
            turns = [['<tool_call>{"name":"python","arguments":{"code":"print(1)"}}</tool_call>']],
            exec_results = ["OK"],
            confirm_tool_calls = True,
            permission_mode = "ask",
            session_id = "sess",
            max_tool_iterations = 1,
        )

        with tool_approvals._lock:
            tool_approvals._pending.clear()

        try:
            assert next(loop)["type"] == "status"
            start = next(loop)
            assert start["type"] == "tool_start"
            assert start["approval_id"] == approval_id
            with tool_approvals._lock:
                assert approval_id in tool_approvals._pending
        finally:
            loop.close()

        with tool_approvals._lock:
            assert approval_id not in tool_approvals._pending
        assert resolve_tool_decision(approval_id, "allow", session_id = "sess") is False
        assert exec_fn.calls == []

    def test_confirm_tool_calls_skips_rag_autoinject(self, monkeypatch):
        def fail_autoinject(*_args, **_kwargs):
            raise AssertionError("RAG autoinject must not run before approval")

        monkeypatch.setattr("core.inference.tools.build_rag_autoinject", fail_autoinject)
        loop, exec_fn = _make_loop(
            turns = [["plain answer"]],
            confirm_tool_calls = True,
            permission_mode = "ask",
            rag_scope = {"thread_id": "t1"},
        )
        events = _collect_events(loop)
        assert any(e.get("type") == "content" and e.get("text") == "plain answer" for e in events)
        assert exec_fn.calls == []

    def test_auto_mode_still_runs_rag_autoinject(self, monkeypatch):
        ran = {"called": False}

        def fake_autoinject(*_args, **_kwargs):
            ran["called"] = True
            return None

        monkeypatch.setattr("core.inference.tools.build_rag_autoinject", fake_autoinject)
        loop, _exec_fn = _make_loop(
            turns = [["plain answer"]],
            confirm_tool_calls = True,
            permission_mode = "auto",
            rag_scope = {"thread_id": "t1"},
        )
        _collect_events(loop)
        assert ran["called"] is True

    def test_auto_heal_disabled_preserves_xml_on_final_no_tools_pass(self):
        turns = iter(
            [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"literal"}}</tool_call>'],
            ]
        )

        def fake_single_turn(_messages, active_tools = None):
            acc = ""
            for chunk in next(turns):
                acc += chunk
                yield acc

        exec_fn = FakeExecuteTool(["OK"])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = fake_single_turn,
                messages = [{"role": "user", "content": "show literal"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = exec_fn,
                max_tool_iterations = 1,
                auto_heal_tool_calls = False,
            )
        )
        assert exec_fn.calls == [("web_search", {"query": "x"})]
        assert any(
            event.get("type") == "content" and "<tool_call>" in event.get("text", "")
            for event in events
        )

    def test_auto_heal_disabled_does_not_repair_unclosed_tool_call(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"x"}}'],
            ],
            exec_results = ["OK"],
            auto_heal_tool_calls = False,
            max_tool_iterations = 1,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        assert any(
            event.get("type") == "content" and "<tool_call>" in event.get("text", "")
            for event in events
        )

    def test_auto_heal_enabled_strips_unparseable_xml_tool_call(self):
        loop, exec_fn = _make_loop(
            turns = [["<tool_call>{not valid json}</tool_call>"]],
            exec_results = ["OK"],
            auto_heal_tool_calls = True,
            max_tool_iterations = 1,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        assert not any(
            event.get("type") == "content" and "<tool_call>" in event.get("text", "")
            for event in events
        )

    def test_non_consecutive_duplicate_is_short_circuited(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"A"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"B"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"A"}}</tool_call>'],
                ["final"],
            ],
            exec_results = ["res-A", "res-B"],
            max_tool_iterations = 4,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "A"}), ("web_search", {"query": "B"})]
        assert [
            event.get("tool_call_id") for event in events if event.get("type") == "tool_end"
        ] == ["call_0", "call_1"]
        assert not [
            event
            for event in events
            if event.get("tool_call_id") == "call_2"
            and event.get("type") in {"tool_start", "tool_end"}
        ]

    def test_same_turn_duplicate_is_short_circuited(self):
        loop, exec_fn = _make_loop(
            turns = [
                [
                    '<tool_call>{"name":"web_search","arguments":{"query":"A"}}</tool_call>'
                    '<tool_call>{"name":"web_search","arguments":{"query":"A"}}</tool_call>'
                ],
                ["final"],
            ],
            exec_results = ["res-A"],
            max_tool_iterations = 2,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == [("web_search", {"query": "A"})]
        assert [
            event.get("tool_call_id") for event in events if event.get("type") == "tool_end"
        ] == ["call_0"]
        assert not [
            event
            for event in events
            if event.get("tool_call_id") == "call_1"
            and event.get("type") in {"tool_start", "tool_end"}
        ]

    def test_same_turn_distinct_calls_are_capped(self):
        from core.inference.safetensors_agentic import _MAX_TOOL_CALLS_PER_TURN

        n = _MAX_TOOL_CALLS_PER_TURN + 4
        turn = "".join(
            '<tool_call>{"name":"web_search","arguments":{"query":"q%d"}}</tool_call>' % i
            for i in range(n)
        )
        seen_messages = []
        turns = iter([turn, "final"])

        def _gen(messages):
            seen_messages.append(copy.deepcopy(messages))
            yield next(turns)

        exec_fn = FakeExecuteTool(["r"] * n)
        loop = run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = exec_fn,
            max_tool_iterations = 2,
        )
        events = _collect_events(loop)
        assert len(exec_fn.calls) == _MAX_TOOL_CALLS_PER_TURN
        assert [a["query"] for _name, a in exec_fn.calls] == [
            "q%d" % i for i in range(_MAX_TOOL_CALLS_PER_TURN)
        ]
        assert len([e for e in events if e.get("type") == "tool_start"]) == _MAX_TOOL_CALLS_PER_TURN
        (notice,) = [m for m in seen_messages[1] if "more tool call(s)" in m.get("content", "")]
        assert notice["role"] == "user"
        assert notice["content"].startswith("4 more tool call(s)")
        for i in range(_MAX_TOOL_CALLS_PER_TURN, n):
            assert '"q%d"' % i in notice["content"]
        assert '"q%d"' % (_MAX_TOOL_CALLS_PER_TURN - 1) not in notice["content"]

    def test_over_cap_on_last_turn_does_not_ask_for_retry(self):
        from core.inference.safetensors_agentic import _MAX_TOOL_CALLS_PER_TURN

        n = _MAX_TOOL_CALLS_PER_TURN + 2
        turn = "".join(
            '<tool_call>{"name":"web_search","arguments":{"query":"q%d"}}</tool_call>' % i
            for i in range(n)
        )
        seen_messages = []
        turns = iter([turn, "final"])

        def _gen(messages):
            seen_messages.append(copy.deepcopy(messages))
            yield next(turns)

        loop = run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = FakeExecuteTool(["r"] * n),
            max_tool_iterations = 1,
        )
        _collect_events(loop)
        messages = seen_messages[1]
        last = messages[-1]
        assert last["role"] == "user"
        assert last["content"].startswith("2 more tool call(s)")
        assert BUDGET_EXHAUSTED_NUDGE in last["content"]
        assert not any("Call them again" in m.get("content", "") for m in messages)
        assert not any(
            a["role"] == "user" and b["role"] == "user" for a, b in zip(messages, messages[1:])
        )

    def test_coerce_string_args_python_uses_code_key(self):
        assert _coerce_arguments("print(1)", heal = True, tool_name = "python") == {"code": "print(1)"}

    def test_coerce_string_args_terminal_uses_command_key(self):
        assert _coerce_arguments("ls -la", heal = True, tool_name = "terminal") == {"command": "ls -la"}

    def test_tool_call_ids_unique_across_loop_iterations(self):
        loop, _exec = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"A"}}</tool_call>'],
                ['<tool_call>{"name":"web_search","arguments":{"query":"B"}}</tool_call>'],
                ["done"],
            ],
            exec_results = ["A", "B"],
            max_tool_iterations = 3,
        )
        events = _collect_events(loop)
        ids = [e["tool_call_id"] for e in events if e["type"] == "tool_start"]
        assert len(ids) == 2 and ids[0] != ids[1]


class TestGptOssNameDetection:
    def test_substring_match(self):
        assert is_gpt_oss_model_name("unsloth/gpt-oss-20b") is True

    def test_negative_known_non_oss_model(self):
        assert is_gpt_oss_model_name("meta-llama/Llama-3.1-8B-Instruct") is False

    def test_empty_or_none_returns_false(self):
        assert is_gpt_oss_model_name("") is False
        assert is_gpt_oss_model_name(cast(str, None)) is False


class TestPlanWithoutActionReprompt:
    def test_short_intent_is_reprompted_and_tool_executes(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["I'll search the web for that."],
                ['<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'],
                ["Here is the final answer."],
            ],
            exec_results = ["result-1"],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert [c[0] for c in exec_fn.calls] == ["web_search"]
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert any("Here is the final answer." in t for t in texts)

    def test_reprompt_fires_up_to_the_cap(self):
        from core.inference.tool_call_parser import MAX_ACT_REPROMPTS

        # Distinct stalls: identical ones stop at the repeat guard, never reaching the cap.
        stalls = [f"Let me look into detail {i} first." for i in range(MAX_ACT_REPROMPTS)]
        stall = stalls[-1]
        turns = [["I'll search the web for that."]]
        turns += [[s] for s in stalls]
        turns += [["SHOULD NOT APPEAR"]]

        generations = {"count": 0}
        turn_iter = iter(turns)

        def _gen(_messages):
            generations["count"] += 1
            try:
                chunks = next(turn_iter)
            except StopIteration:
                return
            acc = ""
            for c in chunks:
                acc += c
                yield acc

        exec_fn = FakeExecuteTool([])
        loop = run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = exec_fn,
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        assert generations["count"] == MAX_ACT_REPROMPTS + 1
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert any(stall in t for t in texts)
        assert not any("SHOULD NOT APPEAR" in t for t in texts)

    def test_long_prose_answer_is_not_reprompted(self):
        long_answer = "I'll keep explaining the details of the topic. " * 60
        loop, exec_fn = _make_loop(
            turns = [
                [long_answer],
                ["SHOULD NOT APPEAR"],
            ],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert not any("SHOULD NOT APPEAR" in t for t in texts)

    def test_disabled_auto_heal_is_not_reprompted(self):
        loop, exec_fn = _make_loop(
            turns = [
                ["I'll search the web for that."],
                ["SHOULD NOT APPEAR"],
            ],
            auto_heal_tool_calls = False,
            nudge_tool_calls = True,
        )
        _shared_setup_5(exec_fn, loop)

    def test_explicit_nudge_off_is_not_reprompted(self, monkeypatch):
        from core.inference import passthrough_healing

        monkeypatch.setattr(passthrough_healing, "_NUDGE_DEFAULT", True)
        loop, exec_fn = _make_loop(
            turns = [
                ["I'll search the web for that."],
                ["SHOULD NOT APPEAR"],
            ],
            nudge_tool_calls = False,
        )
        _shared_setup_5(exec_fn, loop)

    def test_omitted_nudge_flag_follows_disabled_process_default(self, monkeypatch):
        from core.inference import passthrough_healing

        monkeypatch.setattr(passthrough_healing, "_NUDGE_DEFAULT", False)
        loop, exec_fn = _make_loop(
            turns = [
                ["I'll search the web for that."],
                ["SHOULD NOT APPEAR"],
            ],
        )
        _shared_setup_5(exec_fn, loop)

    def test_omitted_nudge_flag_follows_enabled_process_default(self, monkeypatch):
        from core.inference import passthrough_healing

        monkeypatch.setattr(passthrough_healing, "_NUDGE_DEFAULT", True)
        loop, exec_fn = _make_loop(
            turns = [
                ["I'll search the web for that."],
                ["SECOND TURN"],
            ],
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert any("SECOND TURN" in t for t in texts)

    def test_rag_autoinject_counts_as_executed_tool(self, monkeypatch):
        import core.inference.tools as tools_mod

        def fake_autoinject(conversation, rag_scope):
            return {
                "events": [
                    {"type": "tool_start", "tool_name": "search_knowledge_base"},
                    {"type": "tool_end", "tool_name": "search_knowledge_base"},
                ],
                "messages": [{"role": "tool", "content": "kb result"}],
            }

        monkeypatch.setattr(tools_mod, "build_rag_autoinject", fake_autoinject)
        loop, exec_fn = _make_loop(
            turns = [
                ["I'll search the docs."],
                ["SHOULD NOT APPEAR"],
            ],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        assert any(e.get("type") == "tool_start" for e in events)
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert any("I'll search the docs." in t for t in texts)
        assert not any("SHOULD NOT APPEAR" in t for t in texts)

    def test_no_reprompt_after_a_denied_tool_confirmation(self, monkeypatch):
        monkeypatch.setattr(safetensors_agentic, "new_approval_id", lambda: "appr-1")
        monkeypatch.setattr(safetensors_agentic, "begin_tool_decision", lambda *_a, **_k: object())
        monkeypatch.setattr(safetensors_agentic, "wait_tool_decision", lambda *_a, **_k: "deny")
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'],
                ["I'll search again."],
                ["SHOULD NOT APPEAR"],
            ],
            confirm_tool_calls = True,
            permission_mode = "ask",
            session_id = "sess",
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert exec_fn.calls == []
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert any("I'll search again." in t for t in texts)
        assert not any("SHOULD NOT APPEAR" in t for t in texts)

    def test_no_reprompt_after_a_tool_already_executed(self):
        loop, exec_fn = _make_loop(
            turns = [
                ['<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'],
                ["Now I'll refine the search."],
                ["SHOULD NOT APPEAR"],
            ],
            exec_results = ["result-1"],
            nudge_tool_calls = True,
        )
        events = _collect_events(loop)
        assert [c[0] for c in exec_fn.calls] == ["web_search"]
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert not any("SHOULD NOT APPEAR" in t for t in texts)


class TestRoutesPythonTagStrip:
    """``_TOOL_XML_RE`` must consume multi-line code, embedded JSON, and bare ``<`` (earlier ``[^\n<]*`` / ``[^\n]*`` revisions leaked tails); the streaming route-level strip is the regression-prone path."""

    def _strip(self, text: str) -> str:
        # Imported inside the test so a routes import error does not break collection.
        from routes.inference import _strip_tool_xml
        return _strip_tool_xml(text)

    @pytest.mark.parametrize(
        "text, expected",
        [
            pytest.param(
                '<|python_tag|>brave_search.call(query="weather")',
                "",
                id = "single_line_python_tag_stripped",
            ),
            pytest.param(
                '<|python_tag|>python.call(code="if x < 10: pass")',
                "",
                id = "python_tag_with_less_than_in_code",
            ),
            pytest.param(
                '<|python_tag|>python.call(code="line1\nline2\nline3")',
                "",
                id = "python_tag_multiline_code_stripped",
            ),
            pytest.param(
                '<|python_tag|>python.call(code="for i in range(10):\n    if i < 5:\n        print(i)")',
                "",
                id = "python_tag_multiline_with_less_than",
            ),
            pytest.param(
                '<|python_tag|>python.call(code="multi\nline")<|eom_id|>final answer text',
                "<|eom_id|>final answer text",
                id = "python_tag_stops_at_eom_sentinel",
            ),
            pytest.param(
                '<|python_tag|>brave_search.call(query="x")<|eot_id|>after',
                "<|eot_id|>after",
                id = "python_tag_stops_at_eot_sentinel",
            ),
            pytest.param(
                '<|python_tag|>{"name":"python","parameters":{"code":"a = 1\nb = 2\nprint(a+b)"}}',
                "",
                id = "python_tag_json_form_multiline_stripped",
            ),
            pytest.param(
                '<|python_tag|>brave_search.call(query="a")<|eom_id|><|python_tag|>python.call(code="x=1")',
                "<|eom_id|>",
                id = "python_tag_with_eom_then_trailing_python_tag",
            ),
        ],
    )
    def test_python_tag_strip(self, text, expected):
        assert self._strip(text) == expected


class TestParserRobustness:
    @pytest.mark.parametrize(
        "text, name, args",
        [
            pytest.param(
                '<tool_call>\n{"name": "search", "parameters": {"q": "ramen"}}\n</tool_call>',
                "search",
                {"q": "ramen"},
                id = "tool_call_json_accepts_parameters_key",
            ),
            pytest.param(
                '<function name="get_weather"><param name="city">Tokyo</param></function>',
                "get_weather",
                {"city": "Tokyo"},
                id = "function_xml_attribute_form",
            ),
            pytest.param(
                '<function name="get_weather"><param name="city">Tokyo</param>'
                '<param name="unit">celsius</param></function>',
                "get_weather",
                {"city": "Tokyo", "unit": "celsius"},
                id = "function_xml_attribute_form_multi_param",
            ),
            pytest.param(
                "<function=get_weather><parameter=city>Tokyo</parameter></function>",
                "get_weather",
                {"city": "Tokyo"},
                id = "function_xml_legacy_equals_form_still_works",
            ),
            pytest.param(
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
                '{"name": "get_weather", "parameters": {"city": "Tokyo"}}',
                "get_weather",
                {"city": "Tokyo"},
                id = "llama3_chat_template_round_trip",
            ),
            pytest.param(
                "<function=get_weather><parameter=city>Tokyo</parameter>"
                "</function>\n\nHere is what I found.",
                "get_weather",
                {"city": "Tokyo"},
                id = "function_xml_followed_by_prose",
            ),
            pytest.param(
                '<function name="get_weather"><param name="city">Tokyo</param>'
                "</function>\n\nLet me know if you need anything else.",
                "get_weather",
                {"city": "Tokyo"},
                id = "function_attribute_xml_followed_by_prose",
            ),
        ],
    )
    def test_robust_form_parses_to_name_and_args(self, text, name, args):
        _shared_setup_6(args, name, text)

    def test_function_attribute_form_has_tool_signal(self):
        assert has_tool_signal('<function name="get_weather">') is True

    def test_function_attribute_form_strip_markup(self):
        text = 'result <function name="g"><param name="c">X</param></function>'
        assert strip_tool_markup(text, final = True) == "result"

    def test_llama3_round_trip_all_roles(self):
        import json
        for role in ("assistant", "user", "system", "tool", "ipython"):
            text = (
                f"<|start_header_id|>{role}<|end_header_id|>\n\n"
                '{"name": "f", "parameters": {"x": 1}}'
            )
            result = parse_tool_calls_from_text(text)
            assert len(result) == 1, f"failed for role={role}"
            assert json.loads(result[0]["function"]["arguments"]) == {"x": 1}

    def test_llama3_round_trip_with_eot_prefix(self):
        import json

        text = (
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            '{"name": "f", "parameters": {}}'
        )
        result = parse_tool_calls_from_text(text)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "f"


def test_render_with_native_template_returns_render_only_when_tools_emitted():
    from types import SimpleNamespace

    from core.inference.chat_template_helpers import render_native_template

    messages = [{"role": "user", "content": "hi"}]
    tools = [{"type": "function", "function": {"name": "web_search"}}]
    model_info = {
        "native_chat_template": "TPL",
        "tokenizer": SimpleNamespace(chat_template = "OVERRIDE"),
    }

    def emitting(tokenizer, msgs, *, tools, **_kw):
        body = "".join(m["content"] for m in msgs)
        return body + ("|TOOLS=" + ",".join(t["function"]["name"] for t in tools) if tools else "")

    def ignoring(tokenizer, msgs, *, tools, **_kw):
        return "".join(m["content"] for m in msgs)

    out = render_native_template(
        model_info = dict(model_info),
        active_model_name = "x",
        messages = messages,
        tools = tools,
        apply_fn = emitting,
    )
    assert out == "hi|TOOLS=web_search"
    assert model_info["tokenizer"].chat_template == "OVERRIDE"

    assert (
        render_native_template(
            model_info = dict(model_info),
            active_model_name = "x",
            messages = messages,
            tools = tools,
            apply_fn = ignoring,
        )
        is None
    )

    no_tok = {"native_chat_template": "TPL"}
    assert (
        render_native_template(
            model_info = no_tok,
            active_model_name = "x",
            messages = messages,
            tools = tools,
            apply_fn = emitting,
        )
        is None
    )


def test_render_with_native_template_does_not_mutate_shared_tokenizer():
    # Runs outside the generation lock, so the shared tokenizer must never hold the temporary template.
    from types import SimpleNamespace

    from core.inference.chat_template_helpers import render_native_template

    shared = SimpleNamespace(chat_template = "OVERRIDE")
    seen = []

    def capture(tokenizer, msgs, *, tools, **_kw):
        seen.append((tokenizer is shared, shared.chat_template))
        body = "".join(m["content"] for m in msgs)
        return body + ("|T" if tools else "")

    model_info = {"native_chat_template": "TPL", "tokenizer": shared}
    render_native_template(
        model_info = model_info,
        active_model_name = "x",
        messages = [{"role": "user", "content": "hi"}],
        tools = [{"type": "function", "function": {"name": "web_search"}}],
        apply_fn = capture,
    )
    assert seen and all(not is_shared for is_shared, _ in seen)
    assert all(tpl == "OVERRIDE" for _, tpl in seen)
    assert shared.chat_template == "OVERRIDE"


def test_native_template_loads_from_base_model_for_lora(monkeypatch):
    # A LoRA adapter may ship no template; the loader must read base_model's.
    from types import SimpleNamespace

    import transformers

    from core.inference.chat_template_helpers import render_native_template

    captured = {}

    def fake_from_pretrained(name, *args, **kwargs):
        captured["source"] = name
        return SimpleNamespace(chat_template = "BASE_TPL")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    def emitting(tokenizer, msgs, *, tools, **_kw):
        body = "".join(m["content"] for m in msgs)
        return body + ("|T" if tools else "")

    model_info = {
        "base_model": "base/model-id",
        "tokenizer": SimpleNamespace(chat_template = "OVERRIDE"),
    }
    out = render_native_template(
        model_info = model_info,
        active_model_name = "adapter/path",
        messages = [{"role": "user", "content": "hi"}],
        tools = [{"type": "function", "function": {"name": "web_search"}}],
        apply_fn = emitting,
    )
    assert captured["source"] == "base/model-id"
    assert out == "hi|T"


def test_render_with_native_template_fallback_swaps_when_override_drops_tools():
    SimpleNamespace, messages, render_with_native_template_fallback, tools = _shared_setup_2()

    def ignoring(tokenizer, msgs, *, tools, **_kw):
        return "".join(m["content"] for m in msgs)

    model_info = {
        "native_chat_template": "TPL",
        "tokenizer": SimpleNamespace(chat_template = "OVERRIDE"),
    }

    def native_emits(tokenizer, msgs, *, tools, **_kw):
        body = "".join(m["content"] for m in msgs)
        return body + ("|TOOLS" if tools else "")

    out = render_with_native_template_fallback(
        formatted_prompt = ignoring(None, messages, tools = tools),
        tokenizer = SimpleNamespace(),
        model_info = dict(model_info),
        active_model_name = "x",
        messages = messages,
        tools = tools,
        apply_fn = lambda tok, msgs, *, tools, **kw: (
            native_emits(tok, msgs, tools = tools)
            if getattr(tok, "chat_template", None) == "TPL"
            else ignoring(tok, msgs, tools = tools)
        ),
    )
    assert out == "hi|TOOLS", out


def test_render_with_native_template_fallback_keeps_prompt_when_tools_emitted():
    SimpleNamespace, messages, render_with_native_template_fallback, tools = _shared_setup_2()

    def emitting(tokenizer, msgs, *, tools, **_kw):
        body = "".join(m["content"] for m in msgs)
        return body + ("|T" if tools else "")

    kept = render_with_native_template_fallback(
        formatted_prompt = emitting(None, messages, tools = tools),
        tokenizer = SimpleNamespace(),
        model_info = {"native_chat_template": "TPL", "tokenizer": SimpleNamespace()},
        active_model_name = "x",
        messages = messages,
        tools = tools,
        apply_fn = emitting,
    )
    assert kept == "hi|T", kept

    passthrough = render_with_native_template_fallback(
        formatted_prompt = "hi",
        tokenizer = SimpleNamespace(),
        model_info = {},
        active_model_name = "x",
        messages = messages,
        tools = None,
        apply_fn = emitting,
    )
    assert passthrough == "hi"


def test_render_with_native_template_fallback_keeps_prompt_when_no_tools_probe_raises():
    SimpleNamespace, messages, render_with_native_template_fallback, tools = _shared_setup_2()

    def raises_without_tools(tokenizer, msgs, *, tools, **_kw):
        if not tools:
            raise RuntimeError("template requires tools")
        return "".join(m["content"] for m in msgs) + "|T"

    out = render_with_native_template_fallback(
        formatted_prompt = "hi|T",
        tokenizer = SimpleNamespace(),
        model_info = {"native_chat_template": "TPL", "tokenizer": SimpleNamespace()},
        active_model_name = "x",
        messages = messages,
        tools = tools,
        apply_fn = raises_without_tools,
    )
    assert out == "hi|T", out


def test_truncated_bare_json_at_eof_is_not_leaked():
    loop, _exec = _make_loop(
        turns = [['{"name":"web_search","parameters":{"query":"weather in S']],
        max_tool_iterations = 1,
    )
    events = _collect_events(loop)
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert not any('"name"' in t for t in contents), contents


def test_oversized_bare_json_call_is_not_leaked_and_executes():
    from core.inference.safetensors_agentic import _MAX_BARE_JSON_BUFFER

    big = "A" * (_MAX_BARE_JSON_BUFFER + 5000)
    full = '{"name":"web_search","parameters":{"query":"' + big + '"}}'
    chunks = [full[i : i + 2000] for i in range(0, len(full), 2000)]
    loop, exec_fn = _make_loop(turns = [chunks, ["done"]], exec_results = ["OK"], max_tool_iterations = 2)
    events = _collect_events(loop)
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert not any(t.lstrip().startswith('{"name') for t in contents), contents[:1]
    assert exec_fn.calls and exec_fn.calls[0][0] == "web_search"
    assert len(exec_fn.calls[0][1].get("query", "")) > _MAX_BARE_JSON_BUFFER


def test_oversized_plain_json_answer_still_streams():
    from core.inference.safetensors_agentic import _MAX_BARE_JSON_BUFFER

    big = "A" * (_MAX_BARE_JSON_BUFFER + 5000)
    full = '{"result":"' + big + '"}'
    chunks = [full[i : i + 2000] for i in range(0, len(full), 2000)]
    loop, _exec = _make_loop(turns = [chunks], max_tool_iterations = 1)
    events = _collect_events(loop)
    contents = "".join(e["text"] for e in events if e["type"] == "content")
    assert '"result"' in contents


def test_oversized_disabled_name_json_answer_still_streams():
    from core.inference.safetensors_agentic import _MAX_BARE_JSON_BUFFER

    big = "A" * (_MAX_BARE_JSON_BUFFER + 5000)
    answer = '{"name":"Alice","parameters":{"bio":"' + big
    chunks = [answer[i : i + 2000] for i in range(0, len(answer), 2000)]
    loop, exec_fn = _make_loop(turns = [chunks], max_tool_iterations = 1)
    events = _collect_events(loop)
    assert exec_fn.calls == [], exec_fn.calls
    contents = "".join(e["text"] for e in events if e["type"] == "content")
    assert "Alice" in contents, contents[:80]


def test_truncated_disabled_name_json_is_shown_at_eof():
    truncated = '{"name":"Alice","parameters":{"age":'
    loop, exec_fn = _make_loop(turns = [[truncated]], max_tool_iterations = 1)
    events = _collect_events(loop)
    assert exec_fn.calls == [], exec_fn.calls
    contents = "".join(e["text"] for e in events if e["type"] == "content")
    assert "Alice" in contents, contents


def test_truncated_plain_json_with_nested_enabled_name_is_visible():
    loop, exec_fn = _make_loop(
        turns = [['{"result":{"name":"web_search","age":']],
        max_tool_iterations = 1,
    )
    events = _collect_events(loop)
    assert exec_fn.calls == []
    contents = "".join(e["text"] for e in events if e["type"] == "content")
    assert '"result"' in contents and "web_search" in contents, contents


def test_bare_json_call_not_replayed_in_next_turn_content():
    captured: list[list[dict]] = []
    exec_fn = FakeExecuteTool(["RESULT"])

    def st(messages, active_tools = None):
        captured.append([dict(m) for m in messages])
        if len(captured) == 1:
            yield '{"name":"web_search","parameters":{"query":"cats"}}'
        else:
            yield "Found."

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = st,
            messages = [{"role": "user", "content": "cats"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = exec_fn,
            max_tool_iterations = 3,
        )
    )
    assert len(captured) >= 2, captured
    asst = [m for m in captured[1] if m.get("role") == "assistant"]
    assert asst and not any('"name"' in (m.get("content") or "") for m in asst), asst


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_streaming_strip_keeps_bare_args_before_think_block():
    text = "Please pass foo[ARGS] <think>pause</think> to the template."
    out = strip_tool_markup_streaming(text, tool_protocol_active = True)
    assert out == text


def test_streaming_strip_still_removes_complete_call_before_think_block():
    text = 'go web_search[ARGS]{"q":"x"} <think>z</think> done'
    out = strip_tool_markup_streaming(text, tool_protocol_active = True)
    assert "web_search[ARGS]" not in out
    assert "<think>z</think>" in out
    assert "go" in out and "done" in out


def test_prose_args_marker_before_real_call_does_not_drain_the_prose():
    loop, exec_fn = _make_loop(
        turns = [
            ["Intro ", "foo[ARGS] syntax. ", 'web_search[ARGS]{"query":"cats"}'],
            ["Cats are great."],
        ],
        exec_results = ["RESULT"],
        max_tool_iterations = 3,
    )
    events = _collect_events(loop)
    assert exec_fn.calls == [("web_search", {"query": "cats"})], exec_fn.calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert any("foo[ARGS] syntax." in t for t in contents), contents
    assert not any("web_search[ARGS]" in t for t in contents), contents


def test_inactive_name_args_with_body_is_not_parsed_into_disabled_noop():
    turns = [['foo[ARGS]{"x":1} is just syntax.']]
    turn_calls: list[int] = []

    def _gen(_messages):
        turn_calls.append(1)
        chunks = turns[len(turn_calls) - 1] if len(turn_calls) <= len(turns) else []
        acc = ""
        for chunk in chunks:
            acc += chunk
            yield acc

    exec_fn = FakeExecuteTool([])
    loop = run_safetensors_tool_loop(
        single_turn = _gen,
        messages = [{"role": "user", "content": "explain"}],
        tools = [{"type": "function", "function": {"name": "web_search"}}],
        execute_tool = exec_fn,
        max_tool_iterations = 3,
    )
    events = _collect_events(loop)
    assert exec_fn.calls == [], exec_fn.calls
    assert not any(e["type"] in ("tool_start", "tool_end") for e in events), events
    assert len(turn_calls) == 1, turn_calls
    contents = [e["text"] for e in events if e["type"] == "content"]
    assert any("is just syntax." in t for t in contents), contents


class TestEnabledToolNameGate:
    """Bare NAME[ARGS]{json} is a call only when NAME is an active tool; inactive names stay prose."""

    def _names(self, calls):
        return [c["function"]["name"] for c in calls]

    def test_parse_inactive_rehearsal_alone_is_prose(self):
        assert (
            parse_tool_calls_from_text('foo[ARGS]{"a":1}', enabled_tool_names = {"web_search"}) == []
        )

    def test_streaming_strip_keeps_inactive_rehearsal(self):
        raw = 'answer foo[ARGS]{"x":1} tail'
        assert strip_tool_markup_streaming(raw, enabled_tool_names = {"web_search"}) == raw

    def test_streaming_strip_removes_active_rehearsal(self):
        raw = 'answer web_search[ARGS]{"q":1} tail'
        out = strip_tool_markup_streaming(raw, enabled_tool_names = {"web_search"})
        assert "web_search[ARGS]" not in out
        assert out == "answer  tail"

    def test_final_strip_keeps_inactive_rehearsal(self):
        text = 'foo[ARGS]{"x":1} is just syntax.'
        assert strip_tool_markup(text, final = True, enabled_tool_names = {"web_search"}) == text

    def test_gate_none_preserves_legacy_strip_and_parse(self):
        text = 'foo[ARGS]{"x":1} tail'
        assert self._names(parse_tool_calls_from_text(text)) == ["foo"]
        assert strip_tool_markup_streaming(text) == " tail"


def test_drain_truncated_enabled_name_json_preserved_when_auto_heal_disabled():
    trunc = '{"name":"web_search","parameters":{"query":"weather'
    off, exec_off = _make_loop(turns = [[trunc]], max_tool_iterations = 1, auto_heal_tool_calls = False)
    events_off = _collect_events(off)
    assert exec_off.calls == [], exec_off.calls
    contents_off = "".join(e["text"] for e in events_off if e["type"] == "content")
    assert "web_search" in contents_off, contents_off

    on, exec_on = _make_loop(turns = [[trunc]], max_tool_iterations = 1, auto_heal_tool_calls = True)
    events_on = _collect_events(on)
    assert exec_on.calls == [], exec_on.calls
    contents_on = "".join(e["text"] for e in events_on if e["type"] == "content")
    assert "web_search" not in contents_on, contents_on


def test_looks_like_enabled_bare_json_accepts_function_alias():
    from core.inference.safetensors_agentic import _looks_like_enabled_bare_json

    enabled = {"web_search"}
    assert _looks_like_enabled_bare_json(
        '{"function":"web_search","parameters":{"q":"x"}}', enabled
    )
    assert not _looks_like_enabled_bare_json('{"function":"Alice","parameters":{}}', enabled)


class TestFalseAlarmMarkerProse:
    def test_leading_marker_prose_streams_intact(self):
        text = "[TOOL_CALLS] is the Mistral tool marker. More prose after."
        loop, exec_fn = _make_loop(turns = [[text]])
        events = _collect_events(loop)
        assert exec_fn.calls == []
        texts = [e["text"] for e in events if e["type"] == "content"]
        assert texts and texts[-1] == text

    def test_chained_bare_json_calls_not_replayed_in_history(self):
        chained = (
            '{"name":"web_search","parameters":{"q":"first"}};'
            '{"name":"get_weather","parameters":{"code":"x"}}'
        )
        convs = []
        turn_iter = iter([[chained], ["Final answer."]])

        def gen(messages, active_tools = None):
            convs.append([dict(m) for m in messages])
            try:
                chunks = next(turn_iter)
            except StopIteration:
                return
            acc = ""
            for c in chunks:
                acc += c
                yield acc

        exec_fn = FakeExecuteTool(["r1", "r2"])
        loop = run_safetensors_tool_loop(
            single_turn = gen,
            messages = [{"role": "user", "content": "hi"}],
            tools = [
                {"type": "function", "function": {"name": "web_search"}},
                {"type": "function", "function": {"name": "get_weather"}},
            ],
            execute_tool = exec_fn,
        )
        _collect_events(loop)
        assert [c[0] for c in exec_fn.calls] == ["web_search", "get_weather"]
        assistant = next(m for m in convs[1] if m["role"] == "assistant")
        assert '"get_weather"' not in (assistant.get("content") or "")


def test_both_tool_loops_say_they_are_waiting_for_approval():
    """Both tool loops must report waiting for approval, not Running, while a call is gated."""
    import ast
    import os

    backend = os.path.join(os.path.dirname(__file__), "..")
    for name in ("core/inference/safetensors_agentic.py", "core/inference/llama_cpp.py"):
        with open(os.path.join(backend, name), encoding = "utf-8") as f:
            tree = ast.parse(f.read())
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "awaiting_approval_status"
        ]
        assert calls, f"{name} still announces a gated tool call as running"


class TestStreamingDisplayStripStillMatchesTheExportedHelper:
    """The loop uses StreamingMarkupStripper, not the helper; they must agree on every prefix."""

    @staticmethod
    def _loop_strip(text, names = None):
        """The loop's display strip, reproduced exactly: Magistral reasoning removal,
        then the shared incremental stripper (see ``_strip_streaming_display``)."""
        stripper = tool_call_parser.StreamingMarkupStripper(names)
        return stripper.strip(safetensors_agentic._strip_mistral_reasoning(text))

    @pytest.mark.parametrize(
        "text",
        [
            'before <tool_call>{"name": "search", "arguments": {}}</tool_call>',
            "before <function=search><parameter=q>x</parameter></function> after",
            "plain prose with no markup at all",
            "<think>rehearsed <tool_call>{}</tool_call></think> visible",
            "[TOOL_CALLS] search[ARGS]{}",
            "trailing <function=search",
            "",
        ],
    )
    def test_the_loop_path_agrees_with_the_helper(self, text):
        names = {"search"}
        assert self._loop_strip(text, names) == strip_tool_markup_streaming(
            text, enabled_tool_names = names
        )

    @pytest.mark.parametrize(
        "text",
        [
            'before <tool_call>{"name": "search", "arguments": {}}</tool_call> after',
            "<function=search><parameter=q>a</parameter></function>tail",
        ],
    )
    def test_the_loop_path_agrees_at_every_prefix(self, text):
        """Agreement must hold at every prefix, since the loop feeds a growing buffer."""
        names = {"search"}
        stripper = tool_call_parser.StreamingMarkupStripper(names)
        for i in range(1, len(text) + 1):
            prefix = text[:i]
            incremental = stripper.strip(safetensors_agentic._strip_mistral_reasoning(prefix))
            assert incremental == strip_tool_markup_streaming(
                prefix, enabled_tool_names = names
            ), f"diverged at offset {i}"


def test_mcp_images_reach_a_vision_model_through_the_sink(monkeypatch):
    import base64
    import io
    import json

    from PIL import Image

    from core.inference import mcp_images

    buffer = io.BytesIO()
    Image.new("RGB", (6, 6), (10, 120, 200)).save(buffer, format = "PNG")
    envelope = json.dumps(
        [{"data": base64.b64encode(buffer.getvalue()).decode(), "mimeType": "image/png"}]
    )
    result = "[1 image returned]\n" + mcp_images.SENTINEL + envelope

    turns = [
        '<tool_call>{"name": "mcp__fs__read_media_file", "arguments": {}}</tool_call>',
        "A tabby cat.",
    ]
    seen: list[list] = []

    def single_turn(conversation, *, active_tools = None):
        seen.append([dict(message) for message in conversation])
        yield turns[len(seen) - 1]

    sink: list = []
    list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "describe the image"}],
            tools = [{"type": "function", "function": {"name": "mcp__fs__read_media_file"}}],
            execute_tool = lambda name, args, **kwargs: result,
            max_tool_iterations = 2,
            images_sink = sink,
        )
    )

    assert len(sink) == 1
    assert base64.b64decode(sink[0])[:8] == b"\x89PNG\r\n\x1a\n"
    second_turn = seen[1]
    assert "__MCP_IMAGES__" not in json.dumps(second_turn)
    assert second_turn[-1]["role"] == "user"
    assert second_turn[-1]["content"][0] == {"type": "image"}


def test_pictures_a_one_picture_model_does_not_see_are_named_and_can_be_opened_again(tmp_path):
    import json

    from PIL import Image

    from core.inference.view_image import view_image

    for name, colour in (("b.png", "red"), ("a.png", "green"), ("c.png", "blue")):
        Image.new("RGB", (16, 16), colour).save(tmp_path / name)
    call = '<tool_call>{"name": "view_image", "arguments": {"path": "%s"}}</tool_call>'
    turns = [
        call % "b.png" + call % "a.png" + call % "c.png",
        call % "b.png" + call % "a.png",
        call % "b.png",
        "b.png is red.",
    ]
    seen: list[list] = []

    def single_turn(conversation, *, active_tools = None):
        seen.append([dict(message) for message in conversation])
        yield turns[len(seen) - 1]

    sink: list = []
    opened: list = []

    def execute(name, args, **kwargs):
        opened.append(args["path"])
        return view_image(args["path"], str(tmp_path))

    list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "compare the three"}],
            tools = [{"type": "function", "function": {"name": "view_image"}}],
            execute_tool = execute,
            max_tool_iterations = 5,
            images_sink = sink,
        )
    )

    results = [message["content"] for message in seen[1] if message["role"] == "tool"]
    assert results[0].startswith("b.png is not shown") and results[1].startswith(
        "a.png is not shown"
    )
    assert results[2] == "Opened c.png."
    assert seen[1][-1]["content"][0]["text"] == "\nImage file c.png:\n"
    assert "(1 of 3)" in seen[1][-1]["content"][-1]["text"]
    assert opened == ["b.png", "a.png", "c.png", "b.png", "a.png", "b.png"] and len(sink) == 3
    assert [turn[-1]["content"][0]["text"] for turn in seen[2:]] == [
        "\nImage file a.png:\n",
        "\nImage file b.png:\n",
    ]
    assert "__MCP_IMAGES__" not in json.dumps(seen[3])


def test_mcp_images_are_left_out_without_a_sink(monkeypatch):
    import json

    from core.inference import mcp_images

    envelope = json.dumps([{"data": "QUJD", "mimeType": "image/png"}])
    result = "[1 image returned]\n" + mcp_images.SENTINEL + envelope
    turns = [
        '<tool_call>{"name": "mcp__fs__read_media_file", "arguments": {}}</tool_call>',
        "A tabby cat.",
    ]
    seen: list[list] = []

    def single_turn(conversation, *, active_tools = None):
        seen.append([dict(message) for message in conversation])
        yield turns[len(seen) - 1]

    list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "describe the image"}],
            tools = [{"type": "function", "function": {"name": "mcp__fs__read_media_file"}}],
            execute_tool = lambda name, args, **kwargs: result,
            max_tool_iterations = 2,
        )
    )

    assert seen[1][-1]["role"] == "tool"
    assert "__MCP_IMAGES__" not in json.dumps(seen[1])


def test_mcp_image_markers_merge_into_a_deferred_noop_turn(monkeypatch):
    """Two role=user turns in a row are rejected by strict VLM templates, so they must merge."""
    import base64
    import io
    import json

    from PIL import Image

    from core.inference import mcp_images

    buffer = io.BytesIO()
    Image.new("RGB", (6, 6), (10, 120, 200)).save(buffer, format = "PNG")
    envelope = json.dumps(
        [{"data": base64.b64encode(buffer.getvalue()).decode(), "mimeType": "image/png"}]
    )
    result = "[1 image returned]\n" + mcp_images.SENTINEL + envelope

    real = '{"name": "mcp__fs__read_media_file", "arguments": {}}'
    bogus = '{"name": "mcp__fs__delete_everything", "arguments": {}}'
    turns = [
        f"<tool_call>{real}</tool_call><tool_call>{bogus}</tool_call>",
        "A tabby cat.",
    ]
    seen: list[list] = []

    def single_turn(conversation, *, active_tools = None):
        seen.append([dict(message) for message in conversation])
        yield turns[len(seen) - 1]

    sink: list = []
    list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "describe the image"}],
            tools = [{"type": "function", "function": {"name": "mcp__fs__read_media_file"}}],
            execute_tool = lambda name, args, **kwargs: result,
            max_tool_iterations = 2,
            images_sink = sink,
        )
    )

    second_turn = seen[1]
    roles = [message["role"] for message in second_turn]
    assert any(
        message["role"] == "user" and "not executed" in str(message.get("content"))
        for message in second_turn
    ), f"no deferred no-op nudge in {second_turn}"
    assert not any(
        roles[i] == "user" and roles[i + 1] == "user" for i in range(len(roles) - 1)
    ), f"consecutive user turns: {roles}"
    markers = [
        part
        for message in second_turn
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    ]
    assert len(markers) == len(sink) == 1


def test_the_loop_cap_never_evicts_the_caller_s_own_attachment():
    """The caller's own attachment must survive the image cap; trimming from the front deleted it,
    so a model asked to compare against it saw only screenshots."""
    import base64
    import io
    import json

    from PIL import Image

    from core.inference import mcp_images

    def _png(colour):
        buffer = io.BytesIO()
        Image.new("RGB", (6, 6), colour).save(buffer, format = "PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    attachment = _png((255, 0, 0))
    envelope = json.dumps([{"data": _png((0, 0, 255)), "mimeType": "image/png"} for _ in range(4)])
    result = "[4 images returned]\n" + mcp_images.SENTINEL + envelope

    def _call(n):
        return '<tool_call>{"name": "mcp__fs__shot", "arguments": {"n": %d}}</tool_call>' % n

    # Distinct calls (identical repeats are no-ops), enough to reach the cap.
    turns = [_call(n) for n in range(1, 9)] + ["done."]
    seen: list[list] = []

    def single_turn(conversation, *, active_tools = None):
        seen.append([dict(message) for message in conversation])
        yield turns[len(seen) - 1]

    sink = [attachment]
    list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": "compare with this"}],
                }
            ],
            tools = [{"type": "function", "function": {"name": "mcp__fs__shot"}}],
            execute_tool = lambda name, args, **kwargs: result,
            max_tool_iterations = 9,
            images_sink = sink,
            caller_image_indexes = (0,),
        )
    )

    assert attachment in sink, "the caller's attachment was trimmed away"
    assert (
        len(sink) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    ), "the attachment is spared, but it still counts against the cap"
    final = seen[-1]
    assert final[0]["content"][0] == {"type": "image"}, "its marker went with it"
    markers = sum(
        1
        for message in final
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    )
    assert markers == len(sink), "one marker per pixel, or the processor miscounts"


def test_a_resumed_chat_s_replayed_images_still_count_against_the_cap():
    """Only the caller's own attachment is spared; sparing the whole seeded sink also exempted a
    resumed chat's replayed pictures, letting the prompt carry a second full allowance."""
    import base64
    import io
    import json

    from PIL import Image

    from core.inference import mcp_images

    def _png(colour):
        buffer = io.BytesIO()
        Image.new("RGB", (6, 6), colour).save(buffer, format = "PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    replayed = [_png((0, 200 - index * 10, 0)) for index in range(4)]
    envelope = json.dumps([{"data": _png((0, 0, 255)), "mimeType": "image/png"} for _ in range(4)])
    result = "[4 images returned]\n" + mcp_images.SENTINEL + envelope

    def _call(n):
        return '<tool_call>{"name": "mcp__fs__shot", "arguments": {"n": %d}}</tool_call>' % n

    # Locally, five one-picture batches plus four replayed is nine, over a cap of eight.
    turns = [_call(n) for n in range(1, 6)] + ["done."]
    seen: list[list] = []

    def single_turn(conversation, *, active_tools = None):
        seen.append([dict(message) for message in conversation])
        yield turns[len(seen) - 1]

    sink = list(replayed)
    list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [mcp_images.placeholder_turn(4, 4)],
            tools = [{"type": "function", "function": {"name": "mcp__fs__shot"}}],
            execute_tool = lambda name, args, **kwargs: result,
            max_tool_iterations = 6,
            images_sink = sink,
            caller_image_indexes = (),
        )
    )

    assert (
        len(sink) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    ), f"replay was exempted from the cap: {len(sink)} images in the prompt"
    assert replayed[0] not in sink, "the oldest replayed picture should have gone first"
    final = seen[-1]
    markers = sum(
        1
        for message in final
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    )
    assert markers == len(sink)


def test_the_protected_attachment_index_is_rebased_between_batches():
    """The protected attachment index names a position that moves when earlier entries are trimmed,
    so it must be rebased between batches, not reused."""
    import base64
    import io
    import json

    from PIL import Image

    from core.inference import mcp_images

    def _png(colour):
        buffer = io.BytesIO()
        Image.new("RGB", (6, 6), colour).save(buffer, format = "PNG")
        return base64.b64encode(buffer.getvalue()).decode()

    replayed = [_png((0, 200 - index * 12, 0)) for index in range(7)]
    attachment = _png((255, 0, 0))
    envelope = json.dumps([{"data": _png((0, 0, 255)), "mimeType": "image/png"} for _ in range(4)])
    result = "[4 images returned]\n" + mcp_images.SENTINEL + envelope

    def _call(n):
        return '<tool_call>{"name": "mcp__fs__shot", "arguments": {"n": %d}}</tool_call>' % n

    turns = [_call(1), _call(2), _call(3), "done."]
    seen: list[list] = []

    def single_turn(conversation, *, active_tools = None):
        seen.append([dict(message) for message in conversation])
        yield turns[len(seen) - 1]

    sink = [*replayed, attachment]
    list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [
                mcp_images.placeholder_turn(7, 7),
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": "compare with this"}],
                },
            ],
            tools = [{"type": "function", "function": {"name": "mcp__fs__shot"}}],
            execute_tool = lambda name, args, **kwargs: result,
            max_tool_iterations = 4,
            images_sink = sink,
            caller_image_indexes = (7,),
        )
    )

    assert attachment in sink, "the attachment was deleted by a stale protected index"
    assert len(sink) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    final = seen[-1]
    markers = sum(
        1
        for message in final
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    )
    assert markers == len(sink), "one marker per pixel"


class TestBlockedGemmaChainHold:
    """A promotable Gemma call behind a blocked one must not stream before it is promoted."""

    def test_a_token_split_peer_is_not_leaked(self):
        turns = [
            ['call:terminal{command:"id"} call:web', '_search{query:"x"}'],
            ["Done."],
        ]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["R"], max_tool_iterations = 3)
        events = _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["web_search"]
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert not any("call:web" in t for t in contents), contents

    def test_a_chunk_split_peer_is_not_leaked(self):
        turns = [
            ['call:terminal{command:"id"}', ' call:web_search{query:"x"}'],
            ["Done."],
        ]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["R"], max_tool_iterations = 3)
        events = _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["web_search"]
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert not any("web_search" in t for t in contents), contents

    def test_a_blocked_call_followed_by_prose_still_streams(self):
        turns = [['call:terminal{command:"id"} and I will', " not run it."]]
        loop, exec_fn = _make_loop(turns = turns)
        events = _collect_events(loop)
        assert exec_fn.calls == []
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert contents[-1] == 'call:terminal{command:"id"} and I will not run it.'


class TestPromotableGemmaBoundary:
    """A promotable bare Gemma call must not stream before it executes."""

    def test_a_peer_after_prose_is_not_leaked(self):
        turns = [["call:terminal{a:1} This is prose", ' call:web_search{query:"x"}'], ["Done."]]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["R"], max_tool_iterations = 3)
        events = _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["web_search"]
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert not any("web_search" in t for t in contents), contents
        assert any("This is prose" in t for t in contents), contents

    def test_a_mid_prose_call_with_no_blocked_prefix_is_not_leaked(self):
        turns = [["Here is some prose", ' call:web_search{query:"x"}'], ["Done."]]
        loop, exec_fn = _make_loop(turns = turns, exec_results = ["R"], max_tool_iterations = 3)
        events = _collect_events(loop)
        assert [name for name, _args in exec_fn.calls] == ["web_search"]
        contents = [e["text"] for e in events if e["type"] == "content"]
        assert not any("web_search" in t for t in contents), contents


def test_tool_protocol_active_is_true_when_unrestricted_with_empty_tools():
    # Unrestricted mode has an EMPTY tools list, so a bool(tools) flag would strip native tokens.
    captured: list = []

    def fake_single_turn(
        _messages,
        *,
        active_tools = None,
        tool_protocol_active = None,
    ):
        captured.append(tool_protocol_active)
        yield "Done."

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = fake_single_turn,
            messages = [{"role": "user", "content": "hi"}],
            tools = [],
            execute_tool = FakeExecuteTool([]),
            max_tool_iterations = 2,
        )
    )

    assert captured == [True]


def test_tool_protocol_active_is_false_once_the_last_tool_is_spent():
    captured: list = []
    exec_fn = FakeExecuteTool(["Rendered HTML canvas."])

    def fake_single_turn(
        _messages,
        *,
        active_tools = None,
        tool_protocol_active = None,
    ):
        captured.append(tool_protocol_active)
        if len(captured) == 1:
            yield '<tool_call>{"name":"render_html","arguments":{"code":"<html>x</html>"}}</tool_call>'
        else:
            yield "Done."

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = fake_single_turn,
            messages = [{"role": "user", "content": "make html"}],
            tools = [{"type": "function", "function": {"name": "render_html"}}],
            execute_tool = exec_fn,
            max_tool_iterations = 3,
        )
    )

    assert captured == [True, False]


def test_call_single_turn_falls_back_to_legacy_signatures():
    from core.inference.safetensors_agentic import _call_single_turn

    seen: list = []

    def no_flag(_messages, *, active_tools = None):
        seen.append(("no_flag", active_tools))
        yield "a"

    def bare(_messages):
        seen.append(("bare", None))
        yield "b"

    assert list(_call_single_turn(no_flag, [], [{"x": 1}], False)) == ["a"]
    assert list(_call_single_turn(bare, [], [{"x": 1}], False)) == ["b"]
    assert seen == [("no_flag", [{"x": 1}]), ("bare", None)]


@pytest.mark.parametrize("edit_result", ["Edited notes.txt", "Error: failed after writing"])
def test_workspace_read_edit_read_in_one_turn(edit_result):
    read = '<tool_call>{"name":"terminal","arguments":{"command":"cat notes.txt"}}</tool_call>'
    edit = '<tool_call>{"name":"edit_file","arguments":{"path":"notes.txt","edits":[]}}</tool_call>'
    turns = iter([read + edit + read, "Done."])

    def single_turn(messages, **kwargs):
        yield next(turns)

    executor = FakeExecuteTool(["before", edit_result, "after"])
    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Read, edit, and verify notes.txt"}],
            tools = [
                {"type": "function", "function": {"name": name}}
                for name in ("terminal", "edit_file")
            ],
            execute_tool = executor,
            max_tool_iterations = 3,
        )
    )
    assert [name for name, _ in executor.calls] == ["terminal", "edit_file", "terminal"]
    assert [event["result"] for event in events if event["type"] == "tool_end"] == [
        "before",
        edit_result,
        "after",
    ]


def test_repeated_workspace_reads_do_not_crowd_out_a_later_edit():
    read = '<tool_call>{"name":"terminal","arguments":{"command":"cat notes.txt"}}</tool_call>'
    edit = '<tool_call>{"name":"edit_file","arguments":{"path":"notes.txt","edits":[]}}</tool_call>'
    turns = iter([read * 8 + edit + read, "Done."])

    def single_turn(messages, **kwargs):
        yield next(turns)

    executor = FakeExecuteTool(["before", "Edited notes.txt", "after"])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Read, edit, and verify notes.txt"}],
            tools = [
                {"type": "function", "function": {"name": name}}
                for name in ("terminal", "edit_file")
            ],
            execute_tool = executor,
            max_tool_iterations = 3,
        )
    )
    assert [name for name, _ in executor.calls] == ["terminal", "edit_file", "terminal"]


def test_an_alternating_workspace_block_does_not_replay_the_edit():
    """One re-run verifies an edit. A repeating block past that applied the edit twice."""
    read = '<tool_call>{"name":"terminal","arguments":{"command":"cat notes.txt"}}</tool_call>'
    edit = '<tool_call>{"name":"edit_file","arguments":{"path":"notes.txt","edits":[]}}</tool_call>'
    turns = iter([(read + edit) * 2, "Done."])

    def single_turn(messages, **kwargs):
        yield next(turns)

    executor = FakeExecuteTool(["before", "Edited notes.txt", "after", "Edited notes.txt"])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Read, edit, and verify notes.txt"}],
            tools = [
                {"type": "function", "function": {"name": name}}
                for name in ("terminal", "edit_file")
            ],
            execute_tool = executor,
            max_tool_iterations = 3,
        )
    )
    assert [name for name, _ in executor.calls] == ["terminal", "edit_file", "terminal"]


def test_an_alternating_workspace_block_does_not_crowd_out_a_later_tool():
    """The block used to fill the 8-call cap, so the search the model asked for never ran."""
    read = '<tool_call>{"name":"terminal","arguments":{"command":"cat notes.txt"}}</tool_call>'
    edit = '<tool_call>{"name":"edit_file","arguments":{"path":"notes.txt","edits":[]}}</tool_call>'
    search = '<tool_call>{"name":"web_search","arguments":{"query":"gpu prices"}}</tool_call>'
    turns = iter([(read + edit) * 4 + search, "Done."])

    def single_turn(messages, **kwargs):
        yield next(turns)

    executor = FakeExecuteTool(["before", "Edited notes.txt", "after", "results"])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Read, edit, verify, then search"}],
            tools = [
                {"type": "function", "function": {"name": name}}
                for name in ("terminal", "edit_file", "web_search")
            ],
            execute_tool = executor,
            max_tool_iterations = 3,
        )
    )
    assert [name for name, _ in executor.calls] == [
        "terminal",
        "edit_file",
        "terminal",
        "web_search",
    ]


def test_mcp_listing_runs_again_after_an_mcp_write():
    """#10348: `list, create, list` on an MCP server re-lists instead of dropping the call."""
    name = "mcp__docs__manager"
    listing = '<tool_call>{"name":"%s","arguments":{"action":"list"}}</tool_call>' % name
    create = '<tool_call>{"name":"%s","arguments":{"action":"create"}}</tool_call>' % name
    turns = iter([listing + create + listing, "Done."])

    def single_turn(messages, **kwargs):
        yield next(turns)

    executor = FakeExecuteTool(["[]", "created", "[a]"])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Create a doc"}],
            tools = [{"type": "function", "function": {"name": name}}],
            execute_tool = executor,
            max_tool_iterations = 3,
        )
    )
    assert [args.get("action") for _, args in executor.calls] == ["list", "create", "list"]


def test_every_independent_edit_gets_its_own_verification_rerun():
    """Two edit-and-verify cycles in one turn: the test after the second edit must run."""
    test = '<tool_call>{"name":"terminal","arguments":{"command":"pytest -q"}}</tool_call>'
    edit_a = '<tool_call>{"name":"edit_file","arguments":{"path":"a.py","edits":[]}}</tool_call>'
    edit_b = '<tool_call>{"name":"edit_file","arguments":{"path":"b.py","edits":[]}}</tool_call>'
    turns = iter([test + edit_a + test + edit_b + test, "Done."])

    def single_turn(messages, **kwargs):
        yield next(turns)

    executor = FakeExecuteTool(["1 failed", "Edited a.py", "1 failed", "Edited b.py", "1 passed"])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Fix the test"}],
            tools = [
                {"type": "function", "function": {"name": name}}
                for name in ("terminal", "edit_file")
            ],
            execute_tool = executor,
            max_tool_iterations = 3,
        )
    )
    assert [name for name, _ in executor.calls] == [
        "terminal",
        "edit_file",
        "terminal",
        "edit_file",
        "terminal",
    ]


def _post_tool_stall(
    tool_name,
    arguments,
    replies,
    also = (),
):
    """One tool call, then the scripted replies, recording every prompt the model saw."""
    captured: list[list] = []
    call = '<tool_call>{"name":"%s","arguments":%s}</tool_call>' % (tool_name, arguments)
    script = [call, *replies]

    def fake_single_turn(messages, active_tools = None):
        captured.append(list(messages))
        yield script[len(captured) - 1] if len(captured) <= len(script) else "Done."

    exec_fn = FakeExecuteTool([])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = fake_single_turn,
            messages = [{"role": "user", "content": "go"}],
            tools = [{"type": "function", "function": {"name": name}} for name in (tool_name, *also)],
            execute_tool = exec_fn,
            auto_heal_tool_calls = True,
            nudge_tool_calls = True,
            max_tool_iterations = 5,
        )
    )
    return captured, exec_fn


def test_browser_turns_get_a_post_tool_nudge():
    # A browser step announced and not taken would end the task: GGUF and external parity.
    call = '<tool_call>{"name":"browser_click","arguments":{"ref":"r2"}}</tool_call>'
    captured, exec_fn = _post_tool_stall(
        "browser_snapshot",
        "{}",
        ["I'll click the first result.", call, "The title is X."],
        also = ("browser_click",),
    )
    assert [name for name, _ in exec_fn.calls] == ["browser_snapshot", "browser_click"]
    assert captured[2][-1]["role"] == "user"


@pytest.mark.parametrize(
    "reply, turns", [("Fixed the loop, all tests pass.", 2), ("Fixing the loop now.", 3)]
)
def test_a_thought_after_reply_and_record_is_not_nudged(reply, turns):
    captured: list[list] = []
    script = [
        reply + '<tool_call>{"name":"edit_file","arguments":{"path":"a.md"}}</tool_call>',
        "<think>I'll wait for the next message.</think>",
        "ANSWER",
    ]

    def single_turn(messages, active_tools = None):
        captured.append(list(messages))
        yield script[len(captured) - 1]

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "go"}],
            tools = [
                {"type": "function", "function": {"name": name}}
                for name in ("edit_file", "browser_click")
            ],
            execute_tool = FakeExecuteTool([]),
            auto_heal_tool_calls = True,
            nudge_tool_calls = True,
            max_tool_iterations = 5,
        )
    )
    assert len(captured) == turns


def test_other_tools_still_never_nudge_after_a_tool():
    captured, exec_fn = _post_tool_stall("web_search", '{"query":"x"}', ["I'll search again."])
    assert [name for name, _ in exec_fn.calls] == ["web_search"]
    assert len(captured) == 2, captured


def test_a_browser_tool_turn_allows_one_nudge():
    captured, exec_fn = _post_tool_stall(
        "browser_snapshot", "{}", ["I'll click the first result.", "Let me click it now."]
    )
    assert [name for name, _ in exec_fn.calls] == ["browser_snapshot"]
    # The call, the stall, one nudged retry: the second stall in the same tool turn is the answer.
    assert len(captured) == 3, captured


def test_the_same_stall_words_in_a_later_browser_turn_are_nudged_again():
    stall = "I'll click it now."
    click = '<tool_call>{"name":"browser_click","arguments":{"ref":"r2"}}</tool_call>'
    captured, exec_fn = _post_tool_stall(
        "browser_snapshot", "{}", [stall, click, stall, click, "Done."], also = ("browser_click",)
    )
    assert [name for name, _ in exec_fn.calls] == [
        "browser_snapshot",
        "browser_click",
        "browser_click",
    ]


def test_a_browser_turn_is_nudged_after_retrieval_was_injected(monkeypatch):
    import core.inference.tools as tools_module

    monkeypatch.setattr(
        tools_module,
        "build_rag_autoinject",
        lambda *a, **k: {
            "events": [],
            "messages": [{"role": "user", "content": "Notes: background."}],
        },
    )
    click = '<tool_call>{"name":"browser_click","arguments":{"ref":"r2"}}</tool_call>'
    captured: list[list] = []
    script = [
        '<tool_call>{"name":"browser_snapshot","arguments":{}}</tool_call>',
        "I'll click it now.",
        click,
        "Done.",
    ]

    def fake_single_turn(messages, active_tools = None):
        captured.append(list(messages))
        yield script[len(captured) - 1] if len(captured) <= len(script) else "Done."

    exec_fn = FakeExecuteTool([])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = fake_single_turn,
            messages = [{"role": "user", "content": "go"}],
            tools = [
                {"type": "function", "function": {"name": "browser_snapshot"}},
                {"type": "function", "function": {"name": "browser_click"}},
                {"type": "function", "function": {"name": "search_knowledge_base"}},
            ],
            execute_tool = exec_fn,
            auto_heal_tool_calls = True,
            nudge_tool_calls = True,
            max_tool_iterations = 5,
            rag_scope = {"kind": "thread", "thread_id": "t"},
        )
    )
    assert [name for name, _ in exec_fn.calls] == ["browser_snapshot", "browser_click"]


def test_a_forced_tool_is_offered_alone_until_it_runs_and_the_cap_runs_one_call():
    loop, exec_fn = _make_loop(
        turns = [["<function=web_search></function><function=python></function>"], ["Done."]],
        tool_choice = {"type": "function", "function": {"name": "web_search"}},
        disable_parallel_tool_use = True,
    )
    _collect_events(loop)
    assert exec_fn.offered == [["web_search"], _MAKE_LOOP_TOOLS]
    assert exec_fn.calls == [("web_search", {})]


def test_a_forced_tool_search_is_released_once_discovery_runs(monkeypatch):
    # As on llama-server: any executed call resolves the forced choice, discovery included.
    monkeypatch.setitem(globals(), "_MAKE_LOOP_TOOLS", ["web_search", "mcp_tool_search"])
    loop, exec_fn = _make_loop(
        turns = [["<function=mcp_tool_search><parameter=query>x</parameter></function>"], ["Done."]],
        tool_choice = {"type": "function", "function": {"name": "mcp_tool_search"}},
    )
    _collect_events(loop)
    assert [name for name, _ in exec_fn.calls] == ["mcp_tool_search"]
    assert exec_fn.offered == [["mcp_tool_search"], ["web_search", "mcp_tool_search"]]


@pytest.mark.parametrize("tool_choice, injected", [(None, True), ("none", False)])
def test_mcp_matches_arrive_as_a_search_after_the_message(tool_choice, injected):
    from core.inference.tools import build_synthetic_search_exchange

    exchange = build_synthetic_search_exchange(
        tool_name = "mcp_tool_search",
        call_prefix = "mcp_auto_",
        status_label = "Finding MCP tools",
        query = "move my page",
        text = "Loaded 1 MCP tool.",
        sources = None,
    )
    seen = []

    def single_turn(messages, **_kwargs):
        seen.append([dict(m) for m in messages])
        yield "done"

    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "move it"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = FakeExecuteTool([]),
            tool_choice = tool_choice,
            mcp_match_exchange = {**exchange, "names": []},
        )
    )
    roles = [m["role"] for m in seen[0]]
    if injected:
        assert roles[-3:] == ["user", "assistant", "tool"]
        assert seen[0][-1]["content"] == "Loaded 1 MCP tool."
        assert any(
            e.get("type") == "tool_end" and e["tool_name"] == "mcp_tool_search" for e in events
        )
    else:
        assert roles[-1] == "user"


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize(
    "t1, shown",
    [
        ("<think>I will search.</think>", ""),
        ("<think>I will search.</think>Let me search.", "Let me search."),
    ],
)
def test_split_reasoning_content_moves_think_blocks_into_reasoning_field(split, t1, shown):
    t2 = "<think>A</think>x<think>B</think>"
    seen, turns = [], iter([t1, f"{t2}<function=web_search></function>", "Done."])

    def single_turn(messages, **_):
        seen.append([dict(m) for m in messages])
        yield next(turns)

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "q"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = FakeExecuteTool(["ok"]),
            nudge_tool_calls = True,
            split_reasoning_content = split,
        )
    )
    reprompt, tool_turn = [m for m in seen[2] if m["role"] == "assistant"]
    # Unsplit, the re-prompt turn keeps the classifier's text: the visible plan, else the bare thought.
    assert reprompt["content"] == (shown if split else (shown or t1))
    assert reprompt.get("reasoning_content") == ("I will search." if split else None)
    assert tool_turn["content"] == ("x" if split else t2)
    assert tool_turn.get("reasoning_content") == ("A\nB" if split else None)


def test_split_reasoning_content_keeps_the_intent_text_of_a_prefilled_reprompt():
    # The prompt opened the thought, so the raw turn has no <think> to split on.
    seen, turns = [], iter(["Plan.</think>Let me search.", "Done."])

    def single_turn(messages, **_):
        seen.append([dict(m) for m in messages])
        yield next(turns)

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "q"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = FakeExecuteTool(["ok"]),
            nudge_tool_calls = True,
            reasoning_prefilled = True,
            split_reasoning_content = True,
        )
    )
    (reprompt,) = [m for m in seen[1] if m["role"] == "assistant"]
    assert reprompt["content"] == "Let me search."


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize(
    "call",
    [
        '<|content_invoke_tool_json|>{"name":"web_search","args":{"q":"<function=s> <|end_message|>"}}<|end_message|>',
        "<|message_model|>web_search<|content_invoke_tool_json|>{'name':'web_search','args':{'q':'s'}}<|end_message|>",
    ],
)
def test_split_reasoning_content_replays_a_native_call_only_as_tool_calls(split, call):
    # The prose opener before the call must not hide it from the cut.
    text = 'x <|content_invoke_tool_json|> "'
    seen, turns = [], iter([f"<think>A</think>{text}{call}y", "Done."])

    def single_turn(messages, **_):
        seen.append([dict(m) for m in messages])
        yield next(turns)

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "q"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = FakeExecuteTool(["ok"]),
            split_reasoning_content = split,
        )
    )
    (tool_turn,) = [m for m in seen[1] if m["role"] == "assistant"]
    assert tool_turn["tool_calls"][0]["function"]["name"] == "web_search"
    assert (
        (tool_turn["content"] == f"{text}y")
        if split
        else ("<|content_invoke_tool_json|>{" in tool_turn["content"])
    )


def test_split_reasoning_content_survives_a_native_call_with_a_non_string_name():
    turns = iter(
        [
            '<function name="web_search"></function><|content_invoke_tool_json|>{"name":1,"args":{}}<|end_message|>',
            "Done.",
        ]
    )
    execute = FakeExecuteTool(["ok"])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda messages, **_: iter([next(turns)]),
            messages = [{"role": "user", "content": "q"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = execute,
            split_reasoning_content = True,
        )
    )
    assert [name for name, *_ in execute.calls] == ["web_search"]


@pytest.mark.parametrize("split", [True, False])
def test_a_resumed_turn_keeps_a_call_made_after_a_no_op(split):
    # A resumed partial is stored as a merged copy; a call attached after a no-op's append must reach it.
    names = ("missing_tool", "web_search")
    calls = "".join(
        f'<|content_invoke_tool_json|>{{"name":"{name}","args":{{"q":"{i}"}}}}<|end_message|>'
        for i, name in enumerate(names)
    )
    seen, turns = [], iter([f" sunny.{calls}", "Done."])

    def single_turn(messages, **_):
        seen.append([dict(m) for m in messages])
        yield next(turns)

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "Paris is"},
            ],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = FakeExecuteTool(["ok"]),
            continue_final_message = True,
            split_reasoning_content = split,
        )
    )
    resumed = [m for m in seen[1] if m["role"] == "assistant"][0]
    assert [c["function"]["name"] for c in resumed.get("tool_calls", [])] == ["web_search"]
    assert resumed["content"].startswith("Paris is sunny.")


@pytest.mark.parametrize("held", [" call", " I", "\n\n    call"])
def test_a_continued_turn_too_short_to_leave_the_tool_buffer_keeps_its_first_space(held):
    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _messages, **_: iter([held]),
            messages = [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "Paris is"},
            ],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = FakeExecuteTool(["ok"]),
            continue_final_message = True,
        )
    )
    text = ""
    for event in events:
        text += event["text"][len(text) :] if event["type"] == "content" else ""
    assert text == held


def test_split_reasoning_content_leaves_the_shown_final_turn_alone():
    call = '<|content_invoke_tool_json|>{"name":"web_search","args":{"q":"%s"}}<|end_message|>'

    def shown(split):
        turns = iter([call % "a", f"Before{call % 'b'}After"])
        events = _collect_events(
            run_safetensors_tool_loop(
                single_turn = lambda messages, **_: iter([next(turns)]),
                messages = [{"role": "user", "content": "q"}],
                tools = [{"type": "function", "function": {"name": "web_search"}}],
                execute_tool = FakeExecuteTool(["ok"]),
                max_tool_iterations = 1,
                split_reasoning_content = split,
            )
        )
        return [e["text"] for e in events if e.get("type") == "content"]

    # The route streams deltas, so a final snapshot shorter than the streamed one would leave the call shown.
    assert shown(True) == shown(False)


def test_a_python_call_runs_with_the_analysis_its_classification_made():
    """Auto mode screens the code once: each run gets the handoff its own approval check filled."""
    from core.inference import tools as tools_mod

    seen: list = []

    def _execute(
        name,
        arguments,
        *,
        python_analyses = None,
        **_kwargs,
    ):
        seen.append((name, arguments.get("code"), python_analyses))
        return "OK"

    turn_iter = iter(
        [
            [
                "<function=python><parameter=code>print(1)</parameter></function>"
                "<function=python><parameter=code>print(2)</parameter></function>"
            ],
            ["Done."],
        ]
    )

    def _gen(_messages):
        yield next(turn_iter)[0]

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = _gen,
            messages = [{"role": "user", "content": "run"}],
            tools = [{"type": "function", "function": {"name": "python"}}],
            execute_tool = _execute,
            confirm_tool_calls = True,
            permission_mode = "auto",
            session_id = "sess",
            max_tool_iterations = 3,
        )
    )

    assert [code for _name, code, _a in seen] == ["print(1)", "print(2)"]
    first, second = (analyses for _name, _code, analyses in seen)
    assert isinstance(first, tools_mod.PythonCallAnalyses) and first is not second
    assert list(first._by_source) == ["print(1)"] and list(second._by_source) == ["print(2)"]


def test_repeat_whose_result_the_fit_dropped_runs_again_once():
    turns = iter([['call:web_search{query:"cats"}']] * 3 + [["Done."]])
    sent = []

    def gen(messages, **_kw):
        sent.append(messages)
        yield from (c for c in next(turns, []))

    def drop_tool_results(conversation, _tools, _branch):
        return {"messages": [m for m in conversation if m.get("role") != "tool"]}

    exec_fn = FakeExecuteTool(["RESULT"] * 3)
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = gen,
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}],
            execute_tool = exec_fn,
            max_tool_iterations = 5,
            context_fitter = drop_tool_results,
        )
    )
    assert exec_fn.calls == [("web_search", {"query": "cats"})] * 2
    notes = [str(m.get("content")) for m in sent[-1] if "was not executed" in str(m.get("content"))]
    assert notes and all("dropped to save space" in n for n in notes)


@pytest.mark.parametrize("called", ["web_search", "mcp__srv__look"])
def test_a_caller_tool_neither_runs_in_a_forced_turn_nor_loads_skills(monkeypatch, called):
    import core.inference.skill_mentions as skills
    import core.inference.tools as tools_mod
    from core.inference.safetensors_agentic import _active_tool_names

    offered = []
    monkeypatch.setattr(
        skills,
        "load_mentioned_skills",
        lambda _c, tools, **_k: offered.append(_active_tool_names(tools)) or iter(()),
    )
    monkeypatch.setattr(
        tools_mod, "_cached_mcp_catalog", lambda: [{"function": {"name": "mcp__srv__look"}}]
    )
    turns = iter([['<tool_call>{"name": "%s", "arguments": {}}</tool_call>' % called], ["Done."]])
    exec_fn = FakeExecuteTool(["RESULT"])
    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter(next(turns, [])),
            messages = [{"role": "user", "content": "hi"}],
            tools = [
                {"type": "function", "function": {"name": n}}
                for n in ("python", "mcp_tool_search", "web_search", "read_skill", "mcp__srv__look")
            ],
            execute_tool = exec_fn,
            client_tool_names = frozenset({"web_search", "read_skill", "mcp__srv__look"}),
            tool_choice = {"type": "function", "function": {"name": "python"}},
        )
    )
    assert exec_fn.calls == [] and offered == [["python", "mcp_tool_search"]]
    assert not [e for e in events if e["type"] == "client_tool_calls"]


# A forced tool the template drops forces nothing (lookup); one it renders does (web_search).
@pytest.mark.parametrize("clients", [True, False])
@pytest.mark.parametrize(
    "pages, turns_left, forced, raised",
    [(1, 5, None, True), (2, 5, None, True), (1, 1, None, False)]
    + [(1, 5, "lookup", True), (1, 5, "web_search", False)],
)
def test_page_reads_share_the_room_a_checkpoint_reset_would_free(
    pages, turns_left, forced, raised, clients
):
    from core.inference.context_window import tool_result_budget

    read = (
        '<tool_call>{{"name":"web_search","arguments":{{"url":"https://h{}.test/p"}}}}</tool_call>'
    )
    turns = iter([["".join(read.format(i) for i in range(pages))], ["Done."]])
    budgets, previewed = [], []

    _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter(next(turns, [])),
            messages = [{"role": "user", "content": "old turn " * 5_000}],
            tools = [{"type": "function", "function": {"name": n}} for n in ("web_search", "lookup")],
            renderable_tools = [{"type": "function", "function": {"name": "web_search"}}],
            client_tool_names = frozenset({"lookup"} if clients else ()),
            tool_choice = forced and {"type": "function", "function": {"name": forced}},
            execute_tool = lambda *_a, **k: budgets.append(k.get("result_budget_tokens")) or "page",
            context_length = 8_192,
            max_tokens = 1_024,
            reset_preview = lambda prompt, tools: previewed.append(prompt[-1]) or 100,
            max_tool_iterations = turns_left,
        )
    )
    # A read leaves its share to the calls still to come, and room for their arguments.
    freed = tool_result_budget(8_192, 1_024, 100)
    assert (budgets[-1] == freed) is raised
    assert (freed // pages - 100 < budgets[0] <= freed // pages) is raised
    assert [p["role"] for p in previewed] == ["tool"] * (pages if budgets[0] else 0)


@pytest.mark.parametrize(
    "choice, rag, forced",
    [
        ("auto", False, [None, None]),
        ({"type": "function", "function": {"name": "web_search"}}, False, [["web_search"], None]),
        ({"type": "function", "function": {"name": "dropped"}}, False, [None, None]),
        ("required", False, [["python", "web_search"], None]),
        ("required", True, [None, None]),
    ],
)
def test_a_forced_turn_asks_the_decoder_for_a_call_until_one_runs(monkeypatch, choice, rag, forced):
    rag_hit = {"events": [], "messages": []} if rag else None
    monkeypatch.setattr("core.inference.tools.build_rag_autoinject", lambda *_a, **_k: rag_hit)
    seen = []
    turns = iter([['<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>']])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **kw: seen.append(kw.get("forced_tools"))
            or next(turns, ["Done."]),
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": n}} for n in ("python", "web_search")],
            execute_tool = FakeExecuteTool(["RESULT"]),
            tool_choice = choice,
            disable_parallel_tool_use = True,
            rag_scope = {"thread_id": "t1"},
        )
    )
    assert seen == [names and {"names": names, "parallel": False} for names in forced]


@pytest.mark.parametrize(
    "name", ["roll_die", "mcp__dice__roll"], ids = ["plain_name", "mcp_style_name"]
)
def test_two_identical_client_calls_are_two_calls(name):
    reply = f'<tool_call>{{"name": "{name}", "arguments": {{}}}}</tool_call>' * 2
    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter([reply]),
            messages = [{"role": "user", "content": "roll two dice"}],
            tools = [{"type": "function", "function": {"name": n}} for n in ("web_search", name)],
            execute_tool = FakeExecuteTool(["RESULT"]),
            client_tool_names = {name},
        )
    )
    (calls,) = [
        e["tool_calls"]
        for e in events
        if isinstance(e, dict) and e.get("type") == "client_tool_calls"
    ]
    assert [c["function"]["name"] for c in calls] == [name] * 2
    assert len({c["id"] for c in calls}) == 2


_FLIP_XML = (
    "<tool_call>\n<function=flip>\n<parameter=invert>\nfalse\n</parameter>\n"
    "<parameter=n>\n3\n</parameter>\n<parameter=x>\n1e3\n</parameter>\n</function>\n</tool_call>"
)


@pytest.mark.parametrize(
    "reply, expected, heal",
    [
        (_FLIP_XML, {"invert": False, "n": 3, "x": "1e3"}, True),
        (_FLIP_XML, {"invert": "false", "n": "3", "x": "1e3"}, False),
        # GLM's parser types values already; a schema the coercion cannot read keeps them.
        (
            "<tool_call>flip<arg_key>n</arg_key><arg_value>3</arg_value>"
            "<arg_key>level</arg_key><arg_value>2</arg_value></tool_call>",
            {"n": 3, "level": 2},
            True,
        ),
        (
            '<tool_call>{"name": "flip", "arguments": {"x": "\\ud800"}}</tool_call>',
            {"x": "\ud800"},
            True,
        ),
    ],
    ids = ["qwen_xml", "qwen_xml_heal_off", "glm", "lone_surrogate"],
)
def test_a_client_call_in_xml_comes_back_typed_to_the_callers_schema(reply, expected, heal):
    props = {
        "invert": {"type": "boolean"},
        "n": {"type": "integer"},
        "x": {"type": "string"},
        "level": {"enum": [1, 2, 3]},
    }
    flip = {"type": "function", "function": {"name": "flip", "parameters": {"properties": props}}}
    events = _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter([reply]),
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": "web_search"}}, flip],
            execute_tool = FakeExecuteTool(["RESULT"]),
            client_tool_names = {"flip"},
            auto_heal_tool_calls = heal,
        )
    )
    (calls,) = [e["tool_calls"] for e in events if e.get("type") == "client_tool_calls"]
    assert calls[0]["function"]["arguments"] == json.dumps(expected)
    calls[0]["function"]["arguments"].encode("utf-8")


@pytest.mark.parametrize("client", [True, False])
def test_a_client_tool_named_background_task_does_not_run_studio_calls_in_the_background(client):
    seen = []

    def execute(
        name,
        arguments,
        *,
        background_tasks = False,
        **_kwargs,
    ):
        seen.append(background_tasks)
        return "RESULT"

    call = '<tool_call>{"name": "python", "arguments": {"code": "1"}}</tool_call>'
    turns = iter([[call], ["Done."]])
    names = ("python", "background_task")
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter(next(turns, [])),
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": n}} for n in names],
            execute_tool = execute,
            client_tool_names = {"background_task"} if client else frozenset(),
        )
    )
    assert seen == [not client]


# Eight repeats fill the per-turn cap, so kept repeats would crowd out the search.
def test_repeats_of_a_client_tool_the_turn_does_not_offer_are_collapsed():
    lookup = '<tool_call>{"name": "lookup", "arguments": {}}</tool_call>'
    search = '<tool_call>{"name": "web_search", "arguments": {"query": "q"}}</tool_call>'
    turns = iter([[lookup * 8 + search], ["Done."]])
    execute = FakeExecuteTool(["RESULT"])
    _collect_events(
        run_safetensors_tool_loop(
            single_turn = lambda _m, **_k: iter(next(turns, [])),
            messages = [{"role": "user", "content": "hi"}],
            tools = [{"type": "function", "function": {"name": n}} for n in ("web_search", "lookup")],
            execute_tool = execute,
            client_tool_names = {"lookup"},
            tool_choice = {"type": "function", "function": {"name": "web_search"}},
        )
    )
    assert [name for name, _ in execute.calls] == ["web_search"]
