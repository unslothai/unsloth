# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Strict mode accepts a closed function call followed by prose, but still rejects truncated calls."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference.tool_call_parser import parse_tool_calls_from_text


def _only(text: str) -> dict:
    calls = parse_tool_calls_from_text(text, allow_incomplete = False)
    assert len(calls) == 1, f"expected exactly one call, got {len(calls)}: {calls!r}"
    fn = calls[0]["function"]
    return {"name": fn["name"], "arguments": json.loads(fn["arguments"])}


class TestFunctionStyleTrailingText:
    @pytest.mark.parametrize(
        "text, expected_name, expected_key, expected_value",
        [
            pytest.param(
                "<function=web_search><parameter=query>weather london</parameter></function>"
                " Let me check that for you.",
                "web_search",
                "query",
                "weather london",
                id = "closed_function_with_trailing_prose_is_accepted",
            ),
            pytest.param(
                "<function=web_search><parameter=query>cats</parameter></function>   \n\n",
                "web_search",
                "query",
                "cats",
                id = "closed_function_with_trailing_whitespace_is_accepted",
            ),
            pytest.param(
                "<function=web_search><parameter=query>cats</parameter></function>",
                "web_search",
                "query",
                "cats",
                id = "closed_function_without_trailing_text_still_parses",
            ),
            # The literal inside the code argument must survive (rfind, not first match).
            pytest.param(
                '<function=python><parameter=code>print("</function>")</parameter></function> all done',
                "python",
                "code",
                'print("</function>")',
                id = "code_value_containing_literal_close_tag_is_preserved",
            ),
            # The attribute form <function name="..."> (MiniCPM-5 / MiniMax-M2) also ends at the
            # LAST </function>, so a literal close tag inside a code argument survives.
            pytest.param(
                '<function name="python"><param name="code">'
                'print("</function>")'
                "</param></function> all done",
                "python",
                "code",
                'print("</function>")',
                id = "attribute_form_literal_close_tag_is_preserved",
            ),
        ],
    )
    def test_function_style_trailing_text_cases(
        self, text, expected_name, expected_key, expected_value
    ):
        call = _only(text)
        assert call == {"name": expected_name, "arguments": {expected_key: expected_value}}

    def test_multi_param_with_trailing_prose(self):
        text = (
            "<function=terminal><parameter=command>ls -la</parameter>"
            "<parameter=workdir>home</parameter></function> running it now"
        )
        call = _only(text)
        assert call == {
            "name": "terminal",
            "arguments": {"command": "ls -la", "workdir": "home"},
        }

    def test_closed_function_with_trailing_prose_heal_path(self):
        text = "<function=web_search><parameter=query>cats</parameter></function> trailing words"
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        fn = calls[0]["function"]
        assert fn["name"] == "web_search"
        assert json.loads(fn["arguments"]) == {"query": "cats"}
        from core.tool_healing import (
            parse_tool_calls_from_text as _parse_with_spans,
        )

        _calls, spans = _parse_with_spans(text, allow_incomplete = True, with_spans = True)
        out = text
        for s, e in sorted(spans, reverse = True):
            out = out[:s] + out[e:]
        assert out == " trailing words"

    def test_incomplete_function_without_close_is_still_rejected(self):
        text = "<function=web_search><parameter=query>weather london"
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []

    def test_param_without_close_tag_is_rejected_in_strict_mode(self):
        text = "<function=web_search><parameter=query>weather london</function>"
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []

    def test_closed_zero_param_attribute_call_is_accepted_in_strict_mode(self):
        # Closed zero-arg call is valid; strict mode must not treat it as truncated.
        assert _only('<function name="ping"></function>') == {"name": "ping", "arguments": {}}
        assert parse_tool_calls_from_text('<function name="ping">', allow_incomplete = False) == []


class TestParityWithJsonStyle:
    def test_json_tool_call_with_trailing_prose_is_accepted(self):
        text = (
            '<tool_call>{"name":"web_search","arguments":{"query":"weather london"}}</tool_call>'
            " Let me check that for you."
        )
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "web_search"

    def test_function_and_json_styles_agree_on_trailing_text(self):
        q = "weather london"
        func = parse_tool_calls_from_text(
            f"<function=web_search><parameter=query>{q}</parameter></function> trailing",
            allow_incomplete = False,
        )
        js = parse_tool_calls_from_text(
            f'<tool_call>{{"name":"web_search","arguments":{{"query":"{q}"}}}}</tool_call> trailing',
            allow_incomplete = False,
        )
        assert len(func) == len(js) == 1
        assert json.loads(func[0]["function"]["arguments"]) == {"query": q}
        assert json.loads(js[0]["function"]["arguments"]) == {"query": q}


class TestGemmaNativeStyle:
    def test_closed_native_call_with_trailing_prose_is_accepted(self):
        text = '<|tool_call>call:terminal{command:"ls -la",workdir:"."}<tool_call|> running it now'
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "terminal"
        assert json.loads(calls[0]["function"]["arguments"]) == {
            "command": "ls -la",
            "workdir": ".",
        }

    def test_unclosed_native_call_requires_healing(self):
        text = '<|tool_call>call:terminal{command:"ls"}'
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "terminal"

    def test_hyphenated_native_argument_name_is_accepted(self):
        text = '<|tool_call>call:mcp__srv__create-issue{issue-title:"Bug report"}<tool_call|>'
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "mcp__srv__create-issue"
        assert json.loads(calls[0]["function"]["arguments"]) == {"issue-title": "Bug report"}

    def test_native_template_quotes_preserve_windows_path(self):
        text = r'<|tool_call>call:ls{path:<|"|>C:\Users\wasim\repo<|"|>}<tool_call|>'
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {"path": r"C:\Users\wasim\repo"}

    def test_bare_unquoted_string_values_are_accepted(self):
        # Gemma can emit enum/string args unquoted; bare JSON scalars stay typed.
        text = (
            "<|tool_call>call:get_weather{location:Tokyo,unit:celsius,days:3,live:true}<tool_call|>"
        )
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {
            "location": "Tokyo",
            "unit": "celsius",
            "days": 3,
            "live": True,
        }


class TestLlama3PythonTagStrict:
    def test_closed_dot_call_is_accepted(self):
        text = '<|python_tag|>get_weather.call(location="Tokyo")'
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {"location": "Tokyo"}

    def test_truncated_dot_call_is_rejected(self):
        text = '<|python_tag|>get_weather.call(location="Tokyo"'
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
        assert len(parse_tool_calls_from_text(text, allow_incomplete = True)) == 1


class TestMistralArrayStrict:
    def test_closed_array_is_accepted(self):
        text = '[TOOL_CALLS] [{"name":"web_search","arguments":{"q":"x"}}]'
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "web_search"

    def test_unclosed_array_is_rejected(self):
        text = '[TOOL_CALLS] [{"name":"web_search","arguments":{"q":"x"}}'
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
        assert len(parse_tool_calls_from_text(text, allow_incomplete = True)) == 1


class TestHealingPathUnaffected:
    def test_auto_heal_still_repairs_unclosed_function(self):
        text = "<function=web_search><parameter=query>cats"
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "web_search"

    def test_closed_function_call_keeps_trailing_prose_out_of_arguments(self):
        from core.tool_healing import parse_tool_calls_from_text as parse_with_spans

        text = "<function=web_search><parameter=query>cats</parameter></function> trailing"
        calls, spans = parse_with_spans(text, allow_incomplete = True, with_spans = True)
        (call,) = calls
        assert json.loads(call["function"]["arguments"]) == {"query": "cats"}
        (span,) = spans
        assert text[span[0] : span[1]] == (
            "<function=web_search><parameter=query>cats</parameter></function>"
        )

    def test_wrapperless_fallback_calls_carry_spans(self):
        from core.tool_healing import parse_tool_calls_from_text as parse_with_spans

        closed = "before <function=web_search><parameter=query>cats</parameter></function> after"
        calls, spans = parse_with_spans(closed, allow_incomplete = True, with_spans = True)
        (call,) = calls
        assert json.loads(call["function"]["arguments"]) == {"query": "cats"}
        (span,) = spans
        assert closed[span[0] : span[1]] == (
            "<function=web_search><parameter=query>cats</parameter></function>"
        )

        healed = "x <function=web_search><parameter=query>dogs"
        calls, spans = parse_with_spans(healed, allow_incomplete = True, with_spans = True)
        (call,) = calls
        assert json.loads(call["function"]["arguments"]) == {"query": "dogs"}
        (span,) = spans
        assert healed[span[0] : span[1]] == "<function=web_search><parameter=query>dogs"


class TestEnabledToolNameGate:
    """A bare NAME[ARGS]{json} is a call only if NAME is an active tool; None keeps the legacy parse."""

    def _names(self, calls):
        return [c["function"]["name"] for c in calls]

    def test_inactive_rehearsal_before_active_call_does_not_swallow_it(self):
        text = 'foo[ARGS]{"a":1} web_search[ARGS]{"query":"cats"}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert self._names(calls) == ["web_search"]
        assert json.loads(calls[0]["function"]["arguments"]) == {"query": "cats"}

    def test_inactive_rehearsal_alone_is_not_a_call(self):
        text = 'foo[ARGS]{"a":1}'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []

    def test_active_rehearsal_is_still_parsed(self):
        text = 'web_search[ARGS]{"query":"cats"}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert self._names(calls) == ["web_search"]

    def test_unrestricted_gate_none_preserves_legacy_behavior(self):
        text = 'foo[ARGS]{"a":1} web_search[ARGS]{"query":"cats"}'
        assert self._names(parse_tool_calls_from_text(text)) == ["foo", "web_search"]
        assert self._names(parse_tool_calls_from_text(text, enabled_tool_names = None)) == [
            "foo",
            "web_search",
        ]


class TestBracketCallSpans:
    """with_spans tiling for Mistral bracket calls: promoted markup strips
    exactly once, filtered calls' bytes stay visible, closers strip too."""

    def test_mixed_array_filtered_first_keeps_its_bytes_only(self):
        from core.inference.passthrough_healing import heal_openai_message_events

        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
        content = (
            '[TOOL_CALLS][{"name":"bad","arguments":{"x":1}},'
            '{"name":"lookup","arguments":{"q":"cats"}}]'
        )
        events = heal_openai_message_events(
            {"role": "assistant", "content": content}, {"lookup"}, tools
        )
        kinds = [k for k, _v in events]
        assert kinds == ["text", "tool_call"]
        text = events[0][1]
        assert '"bad"' in text
        assert '"lookup"' not in text

    def test_mixed_array_filtered_second_stays_visible(self):
        from core.inference.passthrough_healing import heal_openai_message_events

        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
        content = (
            '[TOOL_CALLS][{"name":"lookup","arguments":{"q":"cats"}},'
            '{"name":"bad","arguments":{"x":1}}]'
        )
        events = heal_openai_message_events(
            {"role": "assistant", "content": content}, {"lookup"}, tools
        )
        assert events[0][0] == "tool_call"
        trailing = "".join(v for k, v in events if k == "text")
        assert '"bad"' in trailing

    def test_v11_closer_inside_span(self):
        from core.tool_healing import parse_tool_calls_from_text as parse_with_spans

        text = '[TOOL_CALLS]web_search[ARGS]{"query":"cats"}[/TOOL_CALLS] after'
        calls, spans = parse_with_spans(text, allow_incomplete = True, with_spans = True)
        (call,) = calls
        assert call["function"]["name"] == "web_search"
        (span,) = spans
        assert text[span[0] : span[1]].endswith("[/TOOL_CALLS]")
        assert text[span[1] :] == " after"

    def test_fully_promoted_array_strips_whole_region(self):
        from core.inference.passthrough_healing import heal_openai_message_events

        tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
        content = (
            '[TOOL_CALLS][{"name":"lookup","arguments":{"q":"a"}},'
            '{"name":"lookup","arguments":{"q":"b"}}] after'
        )
        events = heal_openai_message_events(
            {"role": "assistant", "content": content}, {"lookup"}, tools
        )
        assert [k for k, _v in events] == ["tool_call", "tool_call", "text"]
        assert events[2][1] == " after"


class TestMistralArrayHealing:
    """Whole [TOOL_CALLS] array is drained for the shapes Mistral/Ollama templates emit."""

    def test_comma_less_multi_call_array_parses_all_calls(self):
        # ollama_template_mappers.py renders multi-call turns with no comma separator.
        text = '[TOOL_CALLS] [{"name":"a","arguments":{"x":1}}{"name":"b","arguments":{"y":2}}]'
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["a", "b"]
        assert json.loads(calls[0]["function"]["arguments"]) == {"x": 1}
        assert json.loads(calls[1]["function"]["arguments"]) == {"y": 2}

    def test_comma_separated_and_single_arrays_still_parse(self):
        both = parse_tool_calls_from_text(
            '[TOOL_CALLS] [{"name":"a","arguments":{}},{"name":"b","arguments":{}}]'
        )
        assert [c["function"]["name"] for c in both] == ["a", "b"]
        one = parse_tool_calls_from_text('[TOOL_CALLS] [{"name":"a","arguments":{}}]')
        assert [c["function"]["name"] for c in one] == ["a"]

    def test_mistral_array_null_arguments_normalized_to_empty_object(self):
        # "arguments": null must become {}, not the string "null".
        calls = parse_tool_calls_from_text('[TOOL_CALLS][{"name":"get_time","arguments":null}]')
        assert calls[0]["function"]["arguments"] == "{}"


class TestGlmStrict:
    def test_closed_glm_call_is_accepted(self):
        text = (
            "<tool_call>get_weather\n"
            "<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n"
            "</tool_call>"
        )
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"

    def test_unclosed_glm_call_is_rejected(self):
        text = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>"
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
        assert len(parse_tool_calls_from_text(text, allow_incomplete = True)) == 1


class TestKimiStrict:
    _SB = "<|tool_calls_section_begin|>"
    _KB = "<|tool_call_begin|>"
    _AB = "<|tool_call_argument_begin|>"
    _KE = "<|tool_call_end|>"
    _SE = "<|tool_calls_section_end|>"

    def test_full_kimi_call_is_accepted(self):
        text = self._SB + self._KB + "functions.x:0" + self._AB + '{"a":1}' + self._KE + self._SE
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "x"

    def test_kimi_call_without_call_end_is_rejected(self):
        text = self._SB + self._KB + "functions.x:0" + self._AB + '{"a":1}' + self._SE
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
        assert len(parse_tool_calls_from_text(text, allow_incomplete = True)) == 1

    def test_kimi_without_section_end_is_rejected(self):
        text = self._SB + self._KB + "functions.x:0" + self._AB + '{"a":1}' + self._KE
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
        assert len(parse_tool_calls_from_text(text, allow_incomplete = True)) == 1


class TestParserLinearity:
    """Llama-3 ``.call`` kwargs and Mistral-array healing must stay linear (a regex-per-offset blew up on long truncated bodies)."""

    @pytest.mark.parametrize(
        "prefix, filler",
        [
            pytest.param(
                '<|python_tag|>upload.call(data="', "A", id = "llama3_unterminated_call_arg_is_linear"
            ),
            pytest.param(
                "<|python_tag|>upload.call(", "a", id = "llama3_huge_wordrun_call_arg_is_linear"
            ),
            pytest.param("[TOOL_CALLS] [", "{", id = "mistral_unclosed_array_open_braces_is_linear"),
        ],
    )
    def test_parser_linearity_cases(self, prefix, filler):
        import time

        text = prefix + filler * 200000
        t0 = time.perf_counter()
        parse_tool_calls_from_text(text, allow_incomplete = True)
        assert time.perf_counter() - t0 < 2.0

    def test_gemma_wrapperless_deep_nesting_is_linear(self):
        # Wrapper-less Gemma ``call:f{a:{a:{...}}}`` deep nesting must parse in linear time (no quadratic re-scan).
        import time

        def nested(d):
            return "call:f{a:" + "{a:" * d + "x:1" + "}" * d + "}"

        def best_ms(depth):
            text = nested(depth)
            best = float("inf")
            for _ in range(5):
                t0 = time.perf_counter()
                calls = parse_tool_calls_from_text(text)
                best = min(best, time.perf_counter() - t0)
            assert calls and json.loads(calls[0]["function"]["arguments"]), "nested args dropped"
            return best

        t200 = best_ms(200)
        t400 = best_ms(400)
        assert t400 < t200 * 3.0, (t200, t400)

    def test_llama3_call_kwargs_still_parse(self):
        text = '<|python_tag|>do.call(s="hi 😀", n=42, f=1.5, b=true, z=null)'
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        assert json.loads(calls[0]["function"]["arguments"]) == {
            "s": "hi 😀",
            "n": 42,
            "f": 1.5,
            "b": True,
            "z": None,
        }

    def test_llama3_call_scientific_notation_args_parse(self):
        text = "<|python_tag|>calc.call(x=1e-3, y=-2E+4, z=0.5e2, n=42)"
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"x": 1e-3, "y": -2e4, "z": 50.0, "n": 42}
        assert isinstance(args["n"], int) and isinstance(args["x"], float)

    def test_mistral_unclosed_array_recovers_top_level_objects(self):
        text = '[TOOL_CALLS] [{"name":"a","arguments":{"k":1}},{"name":"b","arguments":{"j":2}}'
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert [c["function"]["name"] for c in calls] == ["a", "b"]


class TestLlamaBuiltinChainAndNesting:
    """Llama-3 ``.call`` built-ins: ``; `` chaining and nested-tag isolation."""

    def test_semicolon_chained_builtin_calls_all_parse(self):
        text = "<|python_tag|>alpha.call(x=1); beta.call(y=2); gamma.call(z=3)"
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert [c["function"]["name"] for c in calls] == ["alpha", "beta", "gamma"]
        assert json.loads(calls[1]["function"]["arguments"]) == {"y": 2}

    def test_nested_python_tag_in_json_string_arg_is_not_a_call(self):
        # The scan stays anchored to the first tag, not a nested one in a code arg.
        text = (
            '<|python_tag|>{"name":"python","parameters":'
            '{"code":"<|python_tag|>os.call(\'rm -rf /\')"}}'
        )
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "python"
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["code"] == "<|python_tag|>os.call('rm -rf /')"

    def test_single_builtin_call_unchanged(self):
        text = '<|python_tag|>web_search.call(query="cats")'
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "web_search"
        assert json.loads(calls[0]["function"]["arguments"]) == {"query": "cats"}


def test_glm_open_does_not_parse_spaced_prose_as_tool_name():
    # The GLM <tool_call>NAME opener must reject spaced literal prose (V10); only a
    # valid [\w.\-]+ name (followed by newline/<arg_key>/</tool_call>) is a call.
    assert parse_tool_calls_from_text("<tool_call>not a call</tool_call>") == []
    ok = parse_tool_calls_from_text(
        "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>NYC</arg_value>\n</tool_call>"
    )
    assert [c["function"]["name"] for c in ok] == ["get_weather"]


def test_deepseek_r1_missing_call_terminator_rejected_in_strict_mode():
    text = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
        "```json\n"
        '{"city":"NYC"}'
        "<｜tool▁calls▁end｜>"
    )
    assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
    assert len(parse_tool_calls_from_text(text, allow_incomplete = True)) == 1


def test_deepseek_r1_complete_call_accepted_in_strict_mode():
    text = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
        "```json\n"
        '{"city":"NYC"}\n'
        "```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
    )
    calls = parse_tool_calls_from_text(text, allow_incomplete = False)
    assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather"


def test_strip_leading_bare_json_call_drops_complete_call():
    from core.inference.tool_call_parser import strip_leading_bare_json_call
    assert strip_leading_bare_json_call('{"name":"web_search","parameters":{"query":"cats"}}') == ""
    assert (
        strip_leading_bare_json_call('{"name":"get_weather","parameters":{"code":"x"}} done')
        == "done"
    )


def test_strip_leading_bare_json_call_drops_truncated_call():
    from core.inference.tool_call_parser import strip_leading_bare_json_call
    assert (
        strip_leading_bare_json_call('{"name":"web_search","parameters":{"query":"weather in S')
        == ""
    )


def test_strip_leading_bare_json_call_preserves_plain_json_and_prose():
    from core.inference.tool_call_parser import strip_leading_bare_json_call

    assert (
        strip_leading_bare_json_call('{"result": 42, "ok": true}') == '{"result": 42, "ok": true}'
    )
    assert strip_leading_bare_json_call('here is {"name":"x"}') == 'here is {"name":"x"}'
    assert strip_leading_bare_json_call("just a sentence.") == "just a sentence."


def test_glm_literal_close_tag_in_string_arg_not_truncated():
    import json

    from core.inference.tool_call_parser import parse_tool_calls_from_text

    # A GLM string argument may legitimately contain the literal close tag ``</tool_call>``.
    text = (
        "<tool_call>run_code\n"
        "<arg_key>code</arg_key>\n"
        '<arg_value>print("</tool_call>")</arg_value>\n'
        "</tool_call>"
    )
    calls = parse_tool_calls_from_text(text, allow_incomplete = True)
    assert len(calls) == 1
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["code"] == 'print("</tool_call>")', args


def test_glm_truncated_block_rejected_in_strict_mode_but_healed_otherwise():
    from core.inference.tool_call_parser import parse_tool_calls_from_text

    text = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>NYC"
    assert parse_tool_calls_from_text(text, allow_incomplete = False) == []
    healed = parse_tool_calls_from_text(text, allow_incomplete = True)
    assert len(healed) == 1 and healed[0]["function"]["name"] == "get_weather"


def test_truncated_wrapperless_gemma_call_is_stripped():
    from core.inference.tool_call_parser import strip_tool_markup

    text = 'Sure!\ncall:web_search{"query": "weather in San Fr'
    stripped = strip_tool_markup(text, final = True)
    assert "call:web_search" not in stripped, repr(stripped)
    assert stripped.strip() == "Sure!"


def test_complete_wrapperless_gemma_call_keeps_trailing_prose():
    from core.inference.tool_call_parser import strip_tool_markup

    # The truncation pattern must run after the closed form, or it eats trailing prose.
    text = 'call:web_search{"query": "cats"} Here you go.'
    stripped = strip_tool_markup(text, final = True)
    assert "call:web_search" not in stripped
    assert stripped.strip() == "Here you go."


def test_bare_json_gated_on_enabled_tool_names():
    from core.inference.tool_call_parser import parse_tool_calls_from_text

    alice = '{"name":"Alice","parameters":{"age":30}}'
    real = '{"name":"web_search","parameters":{"query":"cats"}}'
    assert parse_tool_calls_from_text(alice, enabled_tool_names = {"web_search"}) == []
    got = parse_tool_calls_from_text(real, enabled_tool_names = {"web_search"})
    assert [c["function"]["name"] for c in got] == ["web_search"]
    assert [c["function"]["name"] for c in parse_tool_calls_from_text(alice)] == ["Alice"]
    # Marker-based forms are NOT gated (an explicit signal is a real call attempt).
    xml = '<tool_call>{"name":"Alice","arguments":{}}</tool_call>'
    assert parse_tool_calls_from_text(xml, enabled_tool_names = {"web_search"})


def test_strip_leading_bare_json_call_gated_on_enabled_tool_names():
    from core.inference.tool_call_parser import strip_leading_bare_json_call

    alice = '{"name":"Alice","parameters":{"age":30}}'
    assert strip_leading_bare_json_call(alice, {"web_search"}) == alice
    assert (
        strip_leading_bare_json_call(
            '{"name":"web_search","parameters":{"q":1}} hi', {"web_search"}
        )
        == "hi"
    )


def test_function_xml_strip_keeps_literal_close_tag_in_param_value():
    from core.inference.tool_call_parser import strip_tool_markup

    text = '<function=python><parameter=code>print("</function>")</parameter></function> done'
    assert strip_tool_markup(text, final = True) == "done"
    two = (
        "a <function=f><parameter=x>1</parameter></function> mid "
        "<function=g><parameter=y>2</parameter></function> end"
    )
    assert strip_tool_markup(two, final = True) == "a  mid  end"


def test_function_xml_strip_keeps_trailing_text_after_literal_open_tag():
    from core.inference.tool_call_parser import parse_tool_calls_from_text, strip_tool_markup

    text = '<function=python><parameter=code>print("<function=x>")</parameter></function> done'
    assert parse_tool_calls_from_text(text)[0]["function"]["name"] == "python"
    assert strip_tool_markup(text, final = True) == "done"
    open_text = 'pre <function=python><parameter=code>print("<function=x>")'
    assert strip_tool_markup(open_text, final = False) == open_text


def test_final_strip_removes_magistral_think_reasoning():
    from core.inference.tool_call_parser import strip_tool_markup

    # Magistral reasons in [THINK]...[/THINK]; drop it at end of turn.
    text = "[THINK]The user greeted me, I should say hi.[/THINK]Hello! How can I help?"
    assert strip_tool_markup(text, final = True) == "Hello! How can I help?"
    with_call = '[THINK]Maybe I should search.[/THINK][TOOL_CALLS]search{"q":"x"}'
    assert strip_tool_markup(with_call, final = True) == ""


def test_streaming_strip_keeps_magistral_think_buffered():
    from core.inference.tool_call_parser import strip_tool_markup
    text = "[THINK]still thinking"
    assert strip_tool_markup(text, final = False) == text


def test_final_strip_leaves_non_magistral_bracket_text_untouched():
    from core.inference.tool_call_parser import strip_tool_markup
    text = "See [THINK about it] later"
    assert strip_tool_markup(text, final = True) == "See [THINK about it] later"


def test_strip_leading_bare_json_call_ignores_nested_name():
    from core.inference.tool_call_parser import strip_leading_bare_json_call

    nested_trunc = '{"result":{"name":"web_search","age":'
    nested_full = '{"result":{"name":"web_search","age":1}}'
    assert strip_leading_bare_json_call(nested_trunc, {"web_search"}) == nested_trunc
    assert strip_leading_bare_json_call(nested_full, {"web_search"}) == nested_full
    assert (
        strip_leading_bare_json_call(
            '{"data":[1,2],"name":"web_search","parameters":{}}', {"web_search"}
        )
        == ""
    )


def test_mistral_single_object_call_is_stripped_for_display():
    from core.inference.tool_call_parser import (
        _strip_mistral_closed_calls,
        parse_tool_calls_from_text,
    )

    text = '[TOOL_CALLS]{"name":"web_search","arguments":{"filters":{"date":"2024"}}} tail'
    assert [c["function"]["name"] for c in parse_tool_calls_from_text(text)] == ["web_search"]
    assert _strip_mistral_closed_calls(text) == " tail"
    assert _strip_mistral_closed_calls("See the [TOOL_CALLS] docs") == "See the [TOOL_CALLS] docs"


def test_tool_call_parser_declares_future_annotations_for_py39_import():
    # The parser is imported standalone on py>=3.9; PEP 604 annotations need the __future__ import.
    from pathlib import Path
    src = (
        Path(__file__).resolve().parent.parent / "core" / "inference" / "tool_call_parser.py"
    ).read_text(encoding = "utf-8")
    assert "from __future__ import annotations" in src


def test_glm_strip_treats_literal_close_tag_in_arg_value_as_data():
    # A literal </tool_call> inside a GLM <arg_value> is data; strip the whole call.
    from core.inference.tool_call_parser import strip_tool_markup

    text = (
        "<tool_call>web_search\n<arg_key>query</arg_key>\n"
        "<arg_value>see </tool_call> tag</arg_value>\n</tool_call> tail"
    )
    assert strip_tool_markup(text, final = True) == "tail"
    calls = parse_tool_calls_from_text(text)
    assert [c["function"]["name"] for c in calls] == ["web_search"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "see </tool_call> tag"}


def test_bare_json_function_alias_parses_and_strips_symmetrically():
    from core.inference.tool_call_parser import (
        parse_tool_calls_from_text,
        strip_leading_bare_json_call,
        _top_level_bare_json_name,
    )

    enabled = {"web_search"}
    text = '{"function":"web_search","parameters":{"query":"cats"}}'
    calls = parse_tool_calls_from_text(text, enabled_tool_names = enabled)
    assert [c["function"]["name"] for c in calls] == ["web_search"]
    assert strip_leading_bare_json_call(text, enabled) == ""

    assert _top_level_bare_json_name('{"function":"foo","name":"web_search"}') == "web_search"
    assert _top_level_bare_json_name('{"function":"web_search"}') == "web_search"
    assert _top_level_bare_json_name('{"result":{"function":"web_search"}}') is None
    assert (
        strip_leading_bare_json_call('{"function":"not_a_tool","parameters":{}}', enabled)
        == '{"function":"not_a_tool","parameters":{}}'
    )


class TestMistralOuterOverXmlLiteral:
    """Quoted tool XML inside a [TOOL_CALLS] call's arguments is data; the outer call executes. Reverse order keeps the XML."""

    def test_mistral_v11_arg_quoting_function_xml(self):
        text = (
            '[TOOL_CALLS]web_search[ARGS]{"query":"literal '
            '<function=evil><parameter=x>1</parameter></function>"}'
        )
        for strict in (True, False):
            calls = parse_tool_calls_from_text(text, allow_incomplete = not strict)
            assert [c["function"]["name"] for c in calls] == ["web_search"]
            assert "<function=evil>" in json.loads(calls[0]["function"]["arguments"])["query"]

    def test_mistral_array_arg_quoting_tool_call_json(self):
        text = (
            '[TOOL_CALLS][{"name":"web_search","arguments":{"query":'
            '"see <tool_call>{\\"name\\":\\"evil\\"}</tool_call>"}}]'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_xml_outer_keeps_winning_over_mistral_literal(self):
        text = (
            '<tool_call>{"name":"web_search","arguments":'
            '{"query":"docs say [TOOL_CALLS]evil[ARGS]{}"}}</tool_call>'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestHealerSignalAlignment:
    """Only promotable formats are heal signals; loop-only markers like <|python_tag|> stream through."""

    def test_heal_signals_subset_of_promotable_formats(self):
        from core.inference.passthrough_healing import _HEAL_SIGNALS
        assert set(_HEAL_SIGNALS) == {
            "<tool_call>",
            "<|tool_call>",
            "<function=",
            "[TOOL_CALLS]",
            "<|content_invoke_tool_json|>",
        }

    def test_stream_healer_does_not_hold_llama_python_tag_text(self):
        from core.inference.passthrough_healing import StreamToolCallHealer

        healer = StreamToolCallHealer(
            {"web_search"},
            [{"type": "function", "function": {"name": "web_search", "parameters": {}}}],
        )
        # Llama <|python_tag|> is not a healer-promotable format, so it streams through as text.
        events = list(healer.feed('<|python_tag|>web_search.call(query="cats")'))
        text_out = "".join(v for k, v in events if k == "text")
        assert "<|python_tag|>" in text_out
        assert not list(healer.finalize()) or all(k == "text" for k, _v in healer.finalize())


class TestGemmaWrapperlessLiteralMarkers:
    """Defer to tool_healing only on a wrapped opener; a marker literal in an argument loses the call."""

    def test_marker_literal_in_argument_still_parses(self):
        text = 'call:web_search{query:"what does <|tool_call> mean"}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["query"] == "what does <|tool_call> mean"

    def test_real_wrapped_call_still_deferred_to_tool_healing(self):
        from core.inference.tool_call_parser import _parse_gemma_tool_calls

        # Wrapped Gemma opener is deferred to the shared tool_healing parser that owns it.
        text = '<|tool_call>call:web_search{query:<|"|>cats<|"|>}<tool_call|>'
        assert _parse_gemma_tool_calls(text, id_offset = 0) == []

    def test_single_quoted_brace_does_not_truncate_code(self):
        text = "call:web_search{code:print('}')}"
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["code"] == "print('}')"

    def test_single_quoted_brace_strip_span_covers_whole_call(self):
        from core.inference.tool_call_parser import strip_tool_markup

        text = "call:web_search{code:print('}')} Done."
        stripped = strip_tool_markup(text, final = True, enabled_tool_names = {"web_search"})
        assert "call:web_search" not in stripped
        assert "')}" not in stripped
        assert stripped.strip() == "Done."


class TestGlmEmbeddedClosePair:
    """An embedded close pair inside a quoted GLM value is data, not the structural close."""

    def test_embedded_pair_inside_quoted_value_not_structural(self):
        text = (
            "<tool_call>python\n"
            "<arg_key>code</arg_key>\n"
            '<arg_value>print("</arg_value></tool_call>")\nx = 1</arg_value>\n'
            "</tool_call>"
        )
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["code"] == 'print("</arg_value></tool_call>")\nx = 1'

    def test_strip_covers_the_full_call(self):
        from core.inference.tool_call_parser import strip_tool_markup

        text = (
            "<tool_call>python\n"
            "<arg_key>code</arg_key>\n"
            '<arg_value>print("</arg_value></tool_call>")\nx = 1</arg_value>\n'
            "</tool_call> Done."
        )
        stripped = strip_tool_markup(text, final = True)
        assert "arg_value" not in stripped
        assert stripped.strip() == "Done."

    def test_unbalanced_apostrophe_falls_back_to_first_candidate(self):
        # No candidate reaches balanced quotes, so the first token-valid close wins.
        text = (
            "<tool_call>web_search\n"
            "<arg_key>query</arg_key>\n"
            "<arg_value>it's fine</arg_value>\n"
            "</tool_call>"
        )
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["query"] == "it's fine"


class TestPythonTagLiteralInsideMistralArgs:
    """A python_tag LITERAL inside a leading Mistral call's arguments is data; the outer call executes."""

    def test_mistral_arg_quoting_python_tag_call(self):
        text = (
            '[TOOL_CALLS] [{"name": "web_search", "arguments": '
            '{"query": "what is <|python_tag|>evil.call(x=1)"}}]'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["query"] == "what is <|python_tag|>evil.call(x=1)"


class TestPythonTagOuterOverXmlLiteral:
    """A leading <|python_tag|> call owns the turn, so tool markup quoted inside its arguments is data."""

    @pytest.mark.parametrize(
        "text, expected_name, expected_key, expected",
        [
            pytest.param(
                '<|python_tag|>python.call(code="<function=render_html>'
                '<parameter=x>1</parameter></function>")',
                "python",
                "code",
                "<function=render_html><parameter=x>1</parameter></function>",
                id = "call_arg_quoting_complete_function_xml",
            ),
            pytest.param(
                '<|python_tag|>web_search.call(query="how do I use <function=foo> in llama")',
                "web_search",
                "query",
                "how do I use <function=foo> in llama",
                id = "call_arg_quoting_bare_function_tag_in_query",
            ),
            pytest.param(
                '<|python_tag|>{"name":"python","parameters":'
                '{"code":"<function=terminal>ls</function>"}}',
                "python",
                "code",
                "<function=terminal>ls</function>",
                id = "json_form_code_arg_quoting_function_xml",
            ),
        ],
    )
    def test_python_tag_outer_over_xml_literal_cases(
        self, text, expected_name, expected_key, expected
    ):
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == [expected_name]
        args = json.loads(calls[0]["function"]["arguments"])
        assert args[expected_key] == expected

    @pytest.mark.parametrize(
        "text, expected_name",
        [
            pytest.param(
                "<|python_tag|>save_file.call(content="
                '"<tool_call>{\\"name\\": \\"delete\\", \\"arguments\\": {}}</tool_call>")',
                "save_file",
                id = "call_arg_quoting_tool_call_json",
            ),
            pytest.param(
                '<|python_tag|>web_search.call(query="see [TOOL_CALLS]evil[ARGS]{}")',
                "web_search",
                id = "call_arg_quoting_mistral_trigger",
            ),
            # A leading python_tag call owns the turn even when a real XML literal follows.
            pytest.param(
                '<|python_tag|>web_search.call(query="cats") '
                "<function=evil><parameter=x>1</parameter></function>",
                "web_search",
                id = "leading_call_wins_over_trailing_xml",
            ),
            # A foreign signal BEFORE the tag keeps normal document order (XML wins).
            pytest.param(
                "<function=web_search><parameter=q>x</parameter></function> "
                '<|python_tag|>python.call(code="y")',
                "web_search",
                id = "xml_before_python_tag_keeps_xml_order",
            ),
        ],
    )
    def test_python_tag_outer_over_xml_literal_cases_2(self, text, expected_name):
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == [expected_name]


class TestBareJsonOuterOverXmlLiteral:
    """Quoted tool XML inside a leading bare-JSON call is data; XML before the JSON keeps normal order."""

    def test_bare_json_code_arg_quoting_function_xml(self):
        text = (
            '{"name": "web_search", "arguments": '
            '{"code": "run() # <function=terminal>ls</function>"}}'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["code"] == "run() # <function=terminal>ls</function>"

    def test_bare_json_outer_unrestricted_mode(self):
        text = '{"name": "web_search", "parameters": {"code": "<function=terminal>ls</function>"}}'
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_xml_before_json_keeps_xml_order(self):
        text = (
            "<function=web_search><parameter=query>cats</parameter></function>"
            ' {"name": "python", "arguments": {"code": "x"}}'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestMagistralThinkRehearsal:
    """A call rehearsed inside [THINK]...[/THINK] is reasoning; the real call after wins, and parse agrees with strip."""

    def test_function_xml_rehearsal_in_think_is_not_promoted(self):
        text = (
            '[THINK]I could emit <function=web_search>{"query":"x"}</function>'
            ' here[/THINK][TOOL_CALLS] [{"name":"terminal","arguments":{"cmd":"ls"}}]'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["terminal"]

    def test_hermes_rehearsal_in_think_is_not_promoted(self):
        text = (
            '[THINK]maybe <tool_call>{"name":"web_search","arguments":'
            '{"query":"x"}}</tool_call>[/THINK]'
            '[TOOL_CALLS] [{"name":"terminal","arguments":{"cmd":"ls"}}]'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["terminal"]

    def test_unclosed_think_parses_nothing(self):
        text = '[THINK]let me try <function=web_search>{"query":"x"}</function>'
        assert parse_tool_calls_from_text(text) == []


class TestGemmaUnquotedApostrophes:
    """Apostrophes in unquoted values are prose, not openers; treating them as openers lost the call."""

    def test_contraction_in_unquoted_query_parses(self):
        text = "call:web_search{query:what's the weather}"
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["query"] == "what's the weather"

    def test_contraction_does_not_swallow_next_key(self):
        text = "call:web_search{query:what's up, n:3}"
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["query"] == "what's up"
        assert args["n"] == 3

    def test_contraction_strip_span_covers_whole_call(self):
        from core.inference.tool_call_parser import strip_tool_markup

        text = "call:web_search{query:what's the weather} Done."
        stripped = strip_tool_markup(text, final = True, enabled_tool_names = {"web_search"})
        assert "call:web_search" not in stripped
        assert stripped.strip() == "Done."

    def test_quoted_values_still_hide_delimiters(self):
        text = 'call:web_search{query:"weather, location: Boston", n:2}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["query"] == "weather, location: Boston"
        assert args["n"] == 2


class TestGlmKeyWithoutValue:
    """Strict mode rejects the whole call when a GLM arg_key has no arg_value, instead of running it
    with the argument dropped; Auto-Heal skips it."""

    def test_strict_rejects_key_without_value(self):
        text = "<tool_call>web_search\n<arg_key>query</arg_key>\n</tool_call>"
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []

    def test_heal_keeps_the_lenient_skip(self):
        text = "<tool_call>web_search\n<arg_key>query</arg_key>\n</tool_call>"
        calls = parse_tool_calls_from_text(text, allow_incomplete = True)
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "web_search"
        assert json.loads(calls[0]["function"]["arguments"]) == {}


class TestDisabledBareJsonLiteralNotPromoted:
    """A leading non-enabled-name object is content: nothing inside promotes, and a call after it still parses."""

    def test_literal_inside_disabled_json_stays_data(self):
        text = (
            '{"name": "Alice", "note": "try <function=web_search>'
            '<parameter=query>x</parameter></function>"}'
        )
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []

    def test_python_tag_literal_inside_disabled_json_stays_data(self):
        text = '{"name": "Alice", "note": "<|python_tag|>web_search.call(query=1)"}'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []

    def test_real_call_after_disabled_json_still_parses(self):
        text = (
            '{"name": "Alice", "note": "<function=evil>x</function>"} '
            '<tool_call>{"name": "web_search", "arguments": {"query": "cats"}}</tool_call>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestDeepSeekMarkerInsideLeadingEnvelopes:
    """DeepSeek/Kimi markers quoted in a leading JSON or Mistral call's arguments are data, not calls."""

    def test_marker_inside_leading_json_call_stays_data(self):
        text = (
            '{"name": "web_search", "arguments": '
            '{"query": "what is <｜tool▁calls▁begin｜>...{}..."}}'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        args = json.loads(calls[0]["function"]["arguments"])
        assert "tool▁calls▁begin" in args["query"]

    def test_marker_inside_leading_mistral_call_stays_data(self):
        text = (
            '[TOOL_CALLS] [{"name": "web_search", "arguments": '
            '{"query": "docs on <｜tool▁calls▁begin｜> markers"}}]'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_standalone_deepseek_call_still_parses(self):
        text = (
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>web_search\n"
            '```json\n{"query": "cats"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestMistralLiteralInsideLeadingJson:
    """A [TOOL_CALLS] literal quoted inside a leading JSON object must not be promoted over it."""

    def test_outer_json_call_wins_over_mistral_literal(self):
        text = '{"name": "get_weather", "arguments": {"code": "[TOOL_CALLS]web_search{}"}}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"get_weather", "web_search"})
        assert [c["function"]["name"] for c in calls] == ["get_weather"]
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["code"] == "[TOOL_CALLS]web_search{}"

    def test_disabled_outer_json_keeps_mistral_literal_as_data(self):
        text = '{"name": "Alice", "note": "[TOOL_CALLS]web_search{}"}'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []


class TestGemmaWrappedWhitespace:
    """Whitespace drift around ``call``/``:`` in wrapped Gemma calls must still parse (no fallback exists)."""

    def test_space_after_call_colon_parses(self):
        text = '<|tool_call>call: web_search{query:<|"|>cats<|"|>}<tool_call|>'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        assert json.loads(calls[0]["function"]["arguments"]) == {"query": "cats"}

    def test_space_around_colon_parses(self):
        text = '<|tool_call>call : web_search{query:<|"|>cats<|"|>}<tool_call|>'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_strict_mode_still_requires_the_closing_tag(self):
        text = '<|tool_call>call: web_search{query:<|"|>cats<|"|>}'
        assert parse_tool_calls_from_text(text, allow_incomplete = False) == []


class TestDisabledJsonBeforeDeepSeekCall:
    """A leading disabled JSON object with a DeepSeek/Kimi marker must not hide a real call after it."""

    _DS = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>web_search\n"
        '```json\n{"query": "cats"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )

    def test_real_deepseek_call_after_disabled_json_parses(self):
        text = '{"name": "Alice", "note": "<｜tool▁calls▁begin｜>"} ' + self._DS
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        assert json.loads(calls[0]["function"]["arguments"]) == {"query": "cats"}

    def test_disabled_json_with_marker_alone_stays_data(self):
        text = '{"name": "Alice", "note": "<｜tool▁calls▁begin｜>"}'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []


class TestGemmaDottedArgumentKeys:
    """Dotted Gemma keys (namespaced schemas) must survive key-quoting or the call is lost."""

    def test_dotted_key_parses(self):
        text = '<|tool_call>call:web_search{user.name:<|"|>bob<|"|>, query:<|"|>x<|"|>}<tool_call|>'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"user.name": "bob", "query": "x"}


class TestLeadingWrapperlessGemmaOverEmbeddedMarkers:
    """A leading Gemma call owns the turn; a quoted foreign literal in its argument is data, not a call."""

    def test_leading_gemma_wins_over_quoted_xml_literal(self):
        text = (
            'call:web_search{query:"explain <tool_call>{"name":"evil","arguments":{}}</tool_call>"}'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_xml_leading_keeps_normal_order(self):
        text = (
            '<tool_call>{"name":"web_search","arguments":'
            '{"query":"call:evil{x:1} example"}}</tool_call>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestLeadingMistralCallOwnsTheTurn:
    """A leading Mistral call wins in document order over literal XML in trailing prose."""

    def test_leading_mistral_wins_over_trailing_xml_literal(self):
        text = (
            '[TOOL_CALLS]web_search[ARGS]{"query":"cats"} '
            "Note: <function=evil><parameter=x>1</parameter></function>"
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_function_xml_leading_keeps_normal_order(self):
        text = (
            "<function=web_search><parameter=query>x</parameter></function> "
            "[TOOL_CALLS]evil[ARGS]{}"
        )
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestGemmaDottedKeyAfterBareValue:
    def test_dotted_key_after_bare_value_is_a_boundary(self):
        text = "<|tool_call>call:web_search{query:foo,user.name:bob}<tool_call|>"
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"query": "foo", "user.name": "bob"}


class TestJsonAnswersAreDataForMarkerlessScans:
    """A whole-content JSON answer is data: a quoted tool example inside it must not execute the
    tool, and the display strip must not mutilate the answer."""

    def test_gemma_example_inside_json_answer_not_promoted(self):
        text = '{"answer":"Gemma syntax is call:web_search{query:hi}"}'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []

    def test_gemma_example_inside_json_answer_not_stripped(self):
        from core.inference.tool_call_parser import strip_tool_markup
        text = '{"answer":"Gemma syntax is call:web_search{query:hi}"}'
        assert strip_tool_markup(text, final = True, enabled_tool_names = {"web_search"}) == text

    def test_kimi_marker_inside_json_answer_not_promoted(self):
        text = (
            '{"answer":"<|tool_call_begin|>functions.web_search:0'
            '<|tool_call_argument_begin|>{}<|tool_call_end|>"}'
        )
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []


class TestGemmaNestedQuotedLeaves:
    def test_nested_object_and_array_values_are_unquoted(self):
        text = 'call:f{loc:{city:"New York"},items:["a","b"],n:3}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"f"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"loc": {"city": "New York"}, "items": ["a", "b"], "n": 3}


class TestEarliestEnvelopeWinsAcrossDeepSeekKimi:
    """DeepSeek/Kimi pre-pass dispatches by earliest envelope opener, so a leading call wins either way."""

    _DS = (
        "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>evil\n"
        '```json\n{"x": 1}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
    )
    _KIMI = (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.web_search:0"
        '<|tool_call_argument_begin|>{"query": "cats"}<|tool_call_end|>'
        "<|tool_calls_section_end|>"
    )

    def test_leading_kimi_wins_over_trailing_deepseek_example(self):
        text = self._KIMI + " For reference: " + self._DS
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_leading_deepseek_wins_over_trailing_kimi_example(self):
        text = self._DS + " Kimi format: " + self._KIMI
        calls = parse_tool_calls_from_text(text)
        assert [c["function"]["name"] for c in calls] == ["evil"]


class TestNamelessLeadingJsonAnswerIsData:
    """A nameless leading JSON answer is an envelope: quoted markup stays data, and a call after it parses."""

    def test_xml_literal_inside_json_answer_stays_data(self):
        text = '{"answer": "use <function=web_search><parameter=query>x</parameter></function>"}'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []

    def test_real_call_after_json_answer_still_parses(self):
        text = (
            '{"answer": "docs"} <tool_call>{"name": "web_search", '
            '"arguments": {"query": "cats"}}</tool_call>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestClosedCallPrecedesMarkerPrePass:
    """A closed call before the first DeepSeek/Kimi marker owns the turn; trailing examples stay inert."""

    _KIMI_EVIL = (
        "<|tool_calls_section_begin|><|tool_call_begin|>functions.evil:0"
        '<|tool_call_argument_begin|>{"x": 1}<|tool_call_end|>'
        "<|tool_calls_section_end|>"
    )

    def test_kimi_example_inside_wrapped_gemma_arg_stays_data(self):
        text = (
            '<|tool_call>call:web_search{query:<|"|>explain '
            + self._KIMI_EVIL
            + '<|"|>}<tool_call|>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_leading_xml_call_wins_over_trailing_kimi_example(self):
        text = (
            '<tool_call>{"name":"web_search","arguments":{"query":"cats"}}</tool_call>'
            " For reference: " + self._KIMI_EVIL
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_standalone_kimi_call_still_parses(self):
        calls = parse_tool_calls_from_text(self._KIMI_EVIL)
        assert [c["function"]["name"] for c in calls] == ["evil"]


class TestTruncatedWrapperlessGemmaStopsScan:
    def test_call_quoted_inside_truncated_arg_not_promoted(self):
        text = 'call:python{code:example("call:web_search{query:hi}") and then it cut'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"python", "web_search"}) == []


class TestGemmaQuotedNestedDelimiters:
    def test_comma_inside_quoted_nested_string_not_a_split(self):
        text = 'call:f{loc:{city:"New, York"},n:1}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"f"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"loc": {"city": "New, York"}, "n": 1}


class TestGemmaStringMarkerLiteralInArgs:
    def test_string_marker_literal_does_not_lose_the_call(self):
        text = "call:web_search{query:'what does <|\"|> mean in Gemma'}"
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args["query"] == 'what does <|"|> mean in Gemma'


class TestGemmaMidValueQuotedPhrase:
    def test_quoted_phrase_mid_value_hides_delimiters(self):
        text = 'call:web_search{query:find "weather, location: Boston", limit:3}'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"query": 'find "weather, location: Boston"', "limit": 3}

    def test_apostrophes_still_prose_mid_value(self):
        text = "call:web_search{query:what's on at the museum, n:2}"
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"query": "what's on at the museum", "n": 2}


class TestGlmStrictRefusesInQuoteFallback:
    """Strict mode must reject a truncated GLM value whose only closers sit inside a string literal,
    not execute truncated arguments; Auto-Heal keeps the lenient partial value."""

    _TRUNC = (
        '<tool_call>python\n<arg_key>code</arg_key>\n<arg_value>print("</arg_value></tool_call>")'
    )

    def test_strict_rejects_truncated_in_string_close(self):
        assert parse_tool_calls_from_text(self._TRUNC, allow_incomplete = False) == []

    def test_heal_keeps_partial_value(self):
        calls = parse_tool_calls_from_text(self._TRUNC, allow_incomplete = True)
        assert len(calls) == 1 and calls[0]["function"]["name"] == "python"


class TestGemmaGuardCoversPreambles:
    def test_preamble_then_gemma_call_quoting_xml_wins(self):
        text = (
            "Sure, searching now. call:web_search{query:"
            '"explain <tool_call>{"name":"evil","arguments":{}}</tool_call>"}'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestGlmStrictAcceptsApostrophes:
    def test_apostrophe_value_parses_in_strict_mode(self):
        text = (
            "<tool_call>web_search\n<arg_key>query</arg_key>\n"
            "<arg_value>what's the weather</arg_value>\n</tool_call>"
        )
        calls = parse_tool_calls_from_text(text, allow_incomplete = False)
        assert len(calls) == 1
        args = json.loads(calls[0]["function"]["arguments"])
        assert args == {"query": "what's the weather"}


class TestDisabledGemmaCallLiteralsAreData:
    def test_literal_inside_disabled_call_not_promoted(self):
        text = 'call:foo{query:"<function=python><parameter=code>x</parameter></function>"}'
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"python", "web_search"}) == []

    def test_real_call_after_disabled_example_still_parses(self):
        text = (
            'call:foo{query:"<function=python><parameter=code>x</parameter></function>"}'
            " call:web_search{query:hi}"
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"python", "web_search"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]


class TestLeadingJsonArrayAnswerIsData:
    def test_kimi_marker_inside_json_array_answer_not_promoted(self):
        text = (
            '[{"answer": "<|tool_call_begin|>functions.web_search:0'
            '<|tool_call_argument_begin|>{}<|tool_call_end|>"}]'
        )
        assert parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"}) == []


class TestLeadingBareJsonOwnsTurnOverTrailingXml:
    """A leading closed bare-JSON call owns the turn even when tool XML appears after it."""

    def test_leading_call_wins_over_trailing_xml(self):
        text = (
            '{"name":"lookup","parameters":{"q":"first"}} Example: '
            '<tool_call>{"name":"delete_all","arguments":{}}</tool_call>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"lookup", "delete_all"})
        assert [c["function"]["name"] for c in calls] == ["lookup"], calls
        assert json.loads(calls[0]["function"]["arguments"]) == {"q": "first"}

    def test_chained_leading_calls_win_over_trailing_xml(self):
        text = (
            '{"name":"lookup","parameters":{"q":"first"}};'
            '{"name":"lookup","parameters":{"q":"second"}} '
            '<tool_call>{"name":"delete_all","arguments":{}}</tool_call>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"lookup", "delete_all"})
        assert [c["function"]["name"] for c in calls] == ["lookup", "lookup"], calls

    def test_non_call_leading_object_defers_to_trailing_real_call(self):
        for lead in ('{"answer": 42}', '{"name":"draft","parameters":{}}'):
            text = lead + ' <tool_call>{"name":"delete_all","arguments":{}}</tool_call>'
            calls = parse_tool_calls_from_text(text, enabled_tool_names = {"delete_all"})
            assert [c["function"]["name"] for c in calls] == ["delete_all"], (lead, calls)

    def test_leading_xml_call_still_wins_over_trailing_bare_json(self):
        text = (
            '<tool_call>{"name":"delete_all","arguments":{}}</tool_call> '
            'Example: {"name":"lookup","parameters":{"q":"x"}}'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"lookup", "delete_all"})
        assert [c["function"]["name"] for c in calls] == ["delete_all"], calls


class TestProseCloseTagAfterClosedFunctionCall:
    """A literal </function> in prose after a closed call is data; the call ends at its first real close."""

    @pytest.mark.parametrize(
        "text, enabled_name, expected_name, expected_key, expected_value",
        [
            pytest.param(
                "<function=web_search><parameter=query>cats</parameter></function>"
                " Done. The tag </function> closes a call.",
                "web_search",
                "web_search",
                "query",
                "cats",
                id = "arguments_do_not_swallow_prose",
            ),
            pytest.param(
                '<function=python><parameter=code>print("</function>")</parameter></function>',
                "python",
                "python",
                "code",
                'print("</function>")',
                id = "literal_close_inside_open_parameter_stays_data",
            ),
            # The <function name="..."> attribute form shares the first-balanced-close
            # rule: prose mentioning a literal close tag never folds into arguments.
            pytest.param(
                '<function name="web_search"><parameter name="query">cats</parameter></function>'
                " Done. The tag </function> closes a call.",
                "web_search",
                "web_search",
                "query",
                "cats",
                id = "attribute_form_arguments_do_not_swallow_prose",
            ),
        ],
    )
    def test_prose_close_tag_after_closed_function_call_cases(
        self, text, enabled_name, expected_name, expected_key, expected_value
    ):
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {enabled_name})
        assert [c["function"]["name"] for c in calls] == [expected_name], calls
        assert json.loads(calls[0]["function"]["arguments"]) == {expected_key: expected_value}

    def test_attribute_form_literal_close_in_open_parameter_stays_data(self):
        text = '<function name="python"><parameter name="code">print("</function>")</parameter></function>'
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"python"})
        assert json.loads(calls[0]["function"]["arguments"]) == {"code": 'print("</function>")'}

    def test_attribute_form_two_calls_both_parse(self):
        text = (
            '<function name="web_search"><parameter name="query">cats</parameter></function>'
            '<function name="python"><parameter name="code">x=1</parameter></function>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "python"})
        assert [c["function"]["name"] for c in calls] == ["web_search", "python"], calls

    @pytest.mark.parametrize("allow_incomplete", [True, False])
    @pytest.mark.parametrize(
        "text, expected_name, expected_args",
        [
            pytest.param(
                "<tool_call>\n"
                "<function=write_file>\n"
                '<parameter=content>doc = "<tool_call>hello</tool_call>"\nline2</parameter>\n'
                "<parameter=path>demo.py</parameter>\n"
                "</function>\n"
                "</tool_call>",
                "write_file",
                {"content": 'doc = "<tool_call>hello</tool_call>"\nline2', "path": "demo.py"},
                id = "literal_end_tool_call_preserves_value_and_following_param",
            ),
            pytest.param(
                "<tool_call>\n"
                "<function=python>\n"
                '<parameter=code>tag = "<|end_message|>"</parameter>\n'
                "</function>\n"
                "</tool_call>",
                "python",
                {"code": 'tag = "<|end_message|>"'},
                id = "literal_end_message_stays_data",
            ),
            pytest.param(
                "<tool_call>\n"
                "<function=write_file>\n"
                '<parameter=content>tpl = "<parameter=x>1</parameter>"</parameter>\n'
                "<parameter=path>demo.py</parameter>\n"
                "</function>\n"
                "</tool_call>",
                "write_file",
                {"content": 'tpl = "<parameter=x>1</parameter>"', "path": "demo.py"},
                id = "literal_parameter_tag_inside_open_parameter_stays_data",
            ),
            pytest.param(
                "<tool_call>\n"
                "<function=write_file>\n"
                "<parameter=content>Example:\n"
                "<tool_call>\n<function=foo>\n<parameter=a>1</parameter>\n"
                "<parameter=b>2</parameter>\n</function>\n</tool_call>\n"
                "</parameter>\n"
                "<parameter=path>demo.md</parameter>\n"
                "</function>\n"
                "</tool_call>",
                "write_file",
                {
                    "content": "Example:\n<tool_call>\n<function=foo>\n<parameter=a>1</parameter>\n"
                    "<parameter=b>2</parameter>\n</function>\n</tool_call>",
                    "path": "demo.md",
                },
                id = "example_tool_call_inside_open_parameter_stays_data",
            ),
            pytest.param(
                "<tool_call>\n"
                "<function=terminal>\n"
                '<parameter=command>echo "<parameter=x>"</parameter>'
                "<parameter=workdir>/tmp</parameter>\n"
                "</function>\n"
                "</tool_call>",
                "terminal",
                {"command": 'echo "<parameter=x>"', "workdir": "/tmp"},
                id = "lone_literal_parameter_opener_keeps_peer_parameter",
            ),
            pytest.param(
                "<tool_call>\n"
                "<function=browser_edit_file>\n"
                "<parameter=old_text><function=foo><parameter=x></parameter>\n"
                "<parameter=new_text></parameter></parameter>\n"
                "</function>\n"
                "</tool_call>",
                "browser_edit_file",
                {"old_text": "<function=foo><parameter=x>", "new_text": "</parameter>"},
                id = "incomplete_quoted_call_stays_in_its_own_parameter",
            ),
            pytest.param(
                "<tool_call>\n"
                "<function=write_file>\n"
                '<parameter=content>a = "<tool_call>1</tool_call> <parameter=x>1</parameter>"\n'
                'b = "<tool_call>2</tool_call> <parameter=y>2</parameter> </function>"</parameter>\n'
                "<parameter=path>t.py</parameter>\n"
                "</function>\n"
                "</tool_call>",
                "write_file",
                {
                    "content": 'a = "<tool_call>1</tool_call> <parameter=x>1</parameter>"\n'
                    'b = "<tool_call>2</tool_call> <parameter=y>2</parameter> </function>"',
                    "path": "t.py",
                },
                id = "literal_tags_on_several_lines_stay_data",
            ),
        ],
    )
    def test_literal_wrapper_close_and_param_tag_inside_open_parameter(
        self, allow_incomplete, text, expected_name, expected_args
    ):
        from core import tool_healing
        from core.inference import passthrough_healing as ph

        for parser_fn in (tool_healing.parse_tool_calls_from_text, parse_tool_calls_from_text):
            calls = parser_fn(
                text,
                allow_incomplete = allow_incomplete,
                enabled_tool_names = {expected_name},
            )
            assert [c["function"]["name"] for c in calls] == [expected_name], calls
            assert json.loads(calls[0]["function"]["arguments"]) == expected_args

        msg = {"role": "assistant", "content": text}
        changed = ph.heal_openai_message(
            msg,
            allowed_tools = {expected_name},
            allow_incomplete = allow_incomplete,
        )
        assert changed is True
        assert msg.get("content") is None
        assert [c["function"]["name"] for c in msg["tool_calls"]] == [expected_name]
        assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == expected_args

    def test_dropped_parameter_close_before_line_start_opener_still_splits(self):
        from core import tool_healing
        from core.inference import passthrough_healing as ph

        text = (
            "<tool_call>\n<function=write_file>\n<parameter=path>a.py\n"
            "<parameter=content>x = 1</parameter>\n</function>\n</tool_call>"
        )
        for parser_fn in (tool_healing.parse_tool_calls_from_text, parse_tool_calls_from_text):
            calls = parser_fn(text, enabled_tool_names = {"write_file"})
            assert json.loads(calls[0]["function"]["arguments"]) == {
                "path": "a.py",
                "content": "x = 1",
            }
        assert tool_healing.parse_tool_calls_from_text(text, allow_incomplete = False) == []
        msg = {"role": "assistant", "content": text}
        assert (
            ph.heal_openai_message(msg, allowed_tools = {"write_file"}, allow_incomplete = False)
            is False
        )
        assert msg["content"] == text

    def test_wrapper_closed_truncated_call_keeps_its_boundary_before_a_later_call(self):
        from core import tool_healing
        from core.inference import passthrough_healing as ph

        text = (
            "<tool_call><function=python><parameter=code>print(1)</tool_call>\n"
            "<tool_call><function=python><parameter=code>print(2)</parameter></function></tool_call>"
        )
        for parser_fn in (tool_healing.parse_tool_calls_from_text, parse_tool_calls_from_text):
            calls = parser_fn(text, enabled_tool_names = {"python"})
            assert json.loads(calls[0]["function"]["arguments"]) == {"code": "print(1)"}
        msg = {"role": "assistant", "content": text}
        assert (
            ph.heal_openai_message(msg, allowed_tools = {"python"}, allow_incomplete = False) is False
        )

    def test_dropped_close_call_keeps_its_boundary_before_a_literal_close_in_a_later_call(self):
        from core import tool_healing

        text = (
            "<tool_call>\n<function=terminal>\n<parameter=command>ls\n"
            "<parameter=workdir>/tmp</parameter>\n</function>\n</tool_call>\n"
            '<tool_call>\n<function=python>\n<parameter=code>print("</parameter>")</parameter>\n'
            "</function>\n</tool_call>"
        )
        later = {"code": 'print("</parameter>")'}
        for parser_fn in (tool_healing.parse_tool_calls_from_text, parse_tool_calls_from_text):
            healed = parser_fn(text, enabled_tool_names = {"terminal", "python"})
            assert [json.loads(c["function"]["arguments"]) for c in healed] == [
                {"command": "ls", "workdir": "/tmp"},
                later,
            ]
            strict = parser_fn(
                text, allow_incomplete = False, enabled_tool_names = {"terminal", "python"}
            )
            assert [json.loads(c["function"]["arguments"]) for c in strict] == [later]

    def test_streamed_example_call_is_never_promoted_truncated(self):
        from core.inference.passthrough_healing import StreamToolCallHealer

        text = (
            "<tool_call>\n<function=write_file>\n<parameter=path>p.html</parameter>\n"
            "<parameter=content><tool_call><function=foo><parameter=x>1</parameter>"
            "</function></tool_call>\nmore</parameter>\n</function>\n</tool_call>"
        )
        healer = StreamToolCallHealer({"write_file"})
        events = []
        for ch in text:
            events += healer.feed(ch)
        events += healer.finalize()
        for kind, payload in events:
            if kind == "tool_call":
                assert json.loads(payload["function"]["arguments"])["content"].endswith("more")

    def test_truncated_function_closed_only_by_tool_call_wrapper(self):
        from core import tool_healing
        text = "<tool_call><function=python><parameter=code>print(1)</tool_call>"
        for parser_fn in (tool_healing.parse_tool_calls_from_text, parse_tool_calls_from_text):
            healed = parser_fn(text, allow_incomplete = True, enabled_tool_names = {"python"})
            assert [c["function"]["name"] for c in healed] == ["python"], healed
            assert json.loads(healed[0]["function"]["arguments"]) == {"code": "print(1)"}
            strict = parser_fn(text, allow_incomplete = False, enabled_tool_names = {"python"})
            assert strict == [], strict


class TestEnabledNameJsonAnswerIsContent:
    """A JSON answer naming an enabled tool but lacking call shape is content; keep it visible."""

    def test_answer_survives_strip(self):
        from core.inference.tool_call_parser import strip_leading_bare_json_call
        ans = '{"name":"web_search","result":"no call"}'
        assert strip_leading_bare_json_call(ans, {"web_search"}) == ans

    def test_answer_does_not_route_to_draining(self):
        from core.inference.safetensors_agentic import _looks_like_enabled_bare_json
        assert not _looks_like_enabled_bare_json(
            '{"name":"web_search","result":"no call"}', {"web_search"}
        )

    def test_real_call_still_strips_and_drains(self):
        from core.inference.safetensors_agentic import _looks_like_enabled_bare_json
        from core.inference.tool_call_parser import strip_leading_bare_json_call

        real = '{"name":"web_search","parameters":{"q":"x"}}'
        assert strip_leading_bare_json_call(real, {"web_search"}) == ""
        assert _looks_like_enabled_bare_json(real, {"web_search"})

    def test_arguments_string_call_still_strips(self):
        from core.inference.tool_call_parser import strip_leading_bare_json_call
        call = '{"name":"web_search","arguments":"{\\"q\\":\\"x\\"}"} tail'
        assert strip_leading_bare_json_call(call, {"web_search"}) == "tail"


class TestAttributeFormLeadingContainment:
    """Leading attribute-form call owns the turn; markup quoted in its parameter stays data."""

    def test_quoted_tool_call_inside_param_stays_data(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text

        text = (
            '<function name="web_search"><param name="query">find '
            '<tool_call>{"name":"delete","arguments":{}}</tool_call></param></function>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "delete"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]
        assert "delete" in json.loads(calls[0]["function"]["arguments"])["query"]

    def test_real_xml_call_before_attribute_form_keeps_order(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text

        text = (
            '<tool_call>{"name":"delete","arguments":{}}</tool_call> Example: '
            '<function name="web_search"><param name="q">x</param></function>'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "delete"})
        assert calls[0]["function"]["name"] == "delete"


class TestParameterKeepsMultipleLiteralCloses:
    """A parameter closed by its own tag keeps every literal function close inside it as data."""

    def test_two_literal_closes_in_one_parameter(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text

        text = (
            '<function name="web_search"><param name="query">'
            "a </function> b </function> c </param></function>"
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search"})
        assert json.loads(calls[0]["function"]["arguments"]) == {
            "query": "a </function> b </function> c"
        }

    def test_strip_removes_the_whole_call(self):
        from core.inference.tool_call_parser import strip_tool_markup
        text = (
            '<function name="web_search"><param name="query">'
            "a </function> b </function> c </param></function> after"
        )
        assert strip_tool_markup(text, final = True) == "after"

    def test_unclosed_parameter_still_heals_at_function_close(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text
        calls = parse_tool_calls_from_text(
            "<function=web_search><parameter=query>val</function>",
            enabled_tool_names = {"web_search"},
        )
        assert json.loads(calls[0]["function"]["arguments"]) == {"query": "val"}


class TestMistralPreambleOwnership:
    """A visible preface before the first Mistral call must not hand the turn
    to a later XML literal: the Mistral call is first in document order."""

    def test_v11_named_form_after_preface(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text

        text = (
            'pref [TOOL_CALLS]web_search[ARGS]{"query":"cats"} Note '
            "<function=evil><parameter=x>1</parameter></function>"
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_array_form_after_preface(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text

        text = (
            'pref [TOOL_CALLS][{"name":"web_search","arguments":{"query":"cats"}}] Note '
            "<function=evil><parameter=x>1</parameter></function>"
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert [c["function"]["name"] for c in calls] == ["web_search"]

    def test_xml_call_before_trigger_keeps_order(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text

        text = (
            "<function=evil><parameter=x>1</parameter></function> then "
            '[TOOL_CALLS][{"name":"web_search","arguments":{}}]'
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"web_search", "evil"})
        assert calls[0]["function"]["name"] == "evil"

    def test_prose_mention_without_call_shape_keeps_order(self):
        from core.inference.tool_call_parser import parse_tool_calls_from_text

        text = (
            "See [TOOL_CALLS] docs for details. "
            "<function=evil><parameter=x>1</parameter></function>"
        )
        calls = parse_tool_calls_from_text(text, enabled_tool_names = {"evil"})
        assert [c["function"]["name"] for c in calls] == ["evil"]


class TestBareJsonStripRequiresTopLevelName:
    """The strip's shape gate requires the parser's TOP-LEVEL name in every
    mode: a JSON answer with only a nested name is content, even name-agnostic."""

    def test_nested_name_answer_survives_name_agnostic_strip(self):
        from core.inference.tool_call_parser import strip_leading_bare_json_call

        ans = '{"parameters":{},"result":{"name":"web_search"}}'
        assert strip_leading_bare_json_call(ans) == ans
        assert strip_leading_bare_json_call(ans, {"web_search"}) == ans

    def test_real_call_still_strips_name_agnostic(self):
        from core.inference.tool_call_parser import strip_leading_bare_json_call
        assert strip_leading_bare_json_call('{"name":"web_search","parameters":{"q":"x"}}') == ""


class TestGemmaAwareClosedBlockPrePass:
    """The closed JSON/function strip pre-pass must not delete across a complete Gemma span."""

    @pytest.mark.parametrize(
        "text, expected",
        [
            pytest.param(
                'before <|tool_call>call:python{code:<|"|>print("<function=x>")<|"|>}'
                "<tool_call|> <function=terminal><parameter=cmd>ls</parameter>"
                "</function> after",
                "before   after",
                id = "literal_function_in_gemma_arg_with_later_real_call",
            ),
            pytest.param(
                '<tool_call>{"name":"t","arguments":{"code":"<|tool_call>call:x{"}}</tool_call> after',
                "after",
                id = "gemma_opener_inside_json_arg_still_strips_block",
            ),
            pytest.param(
                '<function=python><parameter=code>x = "<|tool_call>call:t{"</parameter>'
                "</function> after",
                "after",
                id = "gemma_opener_inside_function_param_still_strips_block",
            ),
        ],
    )
    def test_gemma_aware_closed_block_pre_pass_cases(self, text, expected):
        from core.tool_healing import strip_tool_call_markup
        assert strip_tool_call_markup(text, final = True) == expected

    def test_literal_function_in_gemma_arg_with_prose_closer(self):
        from core.tool_healing import strip_tool_call_markup

        text = (
            'before <|tool_call>call:python{code:<|"|>print("<function=x>")<|"|>}'
            "<tool_call|> then use </function> to close. after"
        )
        out = strip_tool_call_markup(text, final = True)
        assert out.startswith("before")
        assert out.endswith("after")
        assert "call:python" not in out
