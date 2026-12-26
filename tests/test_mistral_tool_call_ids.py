# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Mistral templates refuse a row whose tool calls and results have no id of 9 characters. Most tool data has none."""

import copy

import pytest

pytest.importorskip("transformers")
pytest.importorskip("unsloth", exc_type = ImportError)

from tokenizers import Tokenizer, models, pre_tokenizers  # noqa: E402
from transformers import PreTrainedTokenizerFast  # noqa: E402

# How the v0.3 / Nemo template checks an id, and how Small 3.2 does.
EXACT = """{%- for message in messages %}
    {%- if message.tool_calls is defined and message.tool_calls is not none %}
        {%- for tool_call in message.tool_calls %}
            {%- if not tool_call.id is defined or tool_call.id|length != 9 %}
                {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}
            {%- endif %}
            {{- "[" + tool_call.id + "]" }}
        {%- endfor %}
    {%- elif message["role"] == "tool" %}
        {%- if not message.tool_call_id is defined or message.tool_call_id|length != 9 %}
            {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}
        {%- endif %}
        {{- message["content"] + "=" + message.tool_call_id }}
    {%- else %}
        {{- message["content"] }}
    {%- endif %}
    {{- "|" }}
{%- endfor %}
"""
AT_LEAST = """{%- for message in messages %}
    {%- if message['tool_calls'] is defined and message['tool_calls'] is not none %}
        {%- if message['content'] is string %}
            {{- message['content'] }}
        {%- elif message['content'] is iterable %}
            {{- message['content'][0]['text'] }}
        {%- endif %}
        {%- for tool in message['tool_calls'] %}
            {%- if tool['id'] is not defined %}{{- raise_exception('Tool ID must be provided!') }}{%- endif %}
            {%- set tool_call_id = tool['id'] %}
            {%- if tool_call_id is not string or tool_call_id|length < 9 %}{{- raise_exception("too short") }}{%- endif %}
            {{- "[" + tool_call_id + "]" }}
        {%- endfor %}
    {%- elif message["role"] == "tool" %}
        {%- set tool_call_id = message['tool_call_id'] %}
        {%- if tool_call_id is not string or tool_call_id|length < 9 %}{{- raise_exception("too short") }}{%- endif %}
        {{- message["content"] + "=" + tool_call_id }}
    {%- else %}
        {{- message["content"] }}
    {%- endif %}
    {{- "|" }}
{%- endfor %}
"""
NO_CHECK = EXACT.replace("!= 9", "== 0").replace("not tool_call.id is defined", "false")


def _render(template, turns):
    core = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token = "<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object = core, unk_token = "<unk>")
    tokenizer.chat_template = template
    before = copy.deepcopy(turns)
    text = tokenizer.apply_chat_template(turns, tokenize = False)
    assert turns == before, "the caller's rows are not changed"
    return text


def _call(name, id = None):
    call = {"type": "function", "function": {"name": name, "arguments": {}}}
    return {**call, "id": id} if id else call


def _calls(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def _result(
    content,
    id = None,
    name = None,
):
    turn = {"role": "tool", "content": content}
    return {**turn, **({"tool_call_id": id} if id else {}), **({"name": name} if name else {})}


USER = {"role": "user", "content": "Q"}


@pytest.mark.parametrize("template", [EXACT, AT_LEAST])
def test_rows_without_ids_render(template):
    row = [USER, _calls(_call("f")), _result("R1"), USER, _calls(_call("f")), _result("R2")]
    want = "Q|[call00001]|R1=call00001|Q|[call00002]|R2=call00002|"
    assert _render(template, row) == want
    long = [USER, _calls(_call("f", "c1")), _result("R1", "c1")]
    assert _render(template, long) == "Q|[call00001]|R1=call00001|"


@pytest.mark.parametrize(
    "results, want",
    [
        ([_result("B", "c2"), _result("A", "c1")], "B=call00002|A=call00001|"),
        ([_result("B", name = "g"), _result("A", name = "f")], "B=call00002|A=call00001|"),
        ([_result("A"), _result("B")], "A=call00001|B=call00002|"),
        ([_result("A"), _result("B", "c1")], "A=call00002|B=call00001|"),
    ],
    ids = ["by id", "by name", "by position", "mixed"],
)
def test_parallel_results_keep_their_call(results, want):
    row = [USER, _calls(_call("f", "c1"), _call("g", "c2")), *results]
    assert _render(EXACT, row) == "Q|[call00001][call00002]|" + want


def test_results_whose_id_no_call_has_go_to_calls_without_one():
    row = [USER, _calls(_call("f")), _result("A", "call_abcdef")]
    assert _render(EXACT, row) == "Q|[call00001]|A=call00001|"


def test_a_function_name_goes_before_the_position():
    calls = _calls(_call("f"), _call("g"))
    row = [USER, calls, _result("B", "external_id"), _result("A", name = "f")]
    assert _render(EXACT, row) == "Q|[call00001][call00002]|B=call00002|A=call00001|"


@pytest.mark.parametrize("template", [EXACT, AT_LEAST])
def test_a_result_with_a_good_id_of_no_call_stops(template):
    row = [USER, _calls(_call("f", "c1"), _call("g", "c2")), _result("A", "abcdefghi")]
    with pytest.raises(Exception, match = "length 9|too short"):
        _render(template, row)


def test_usable_ids_stay_and_are_not_given_twice():
    row = [USER, _calls(_call("f", "abcdefghi")), _result("A", "abcdefghi")]
    assert _render(EXACT, row) == "Q|[abcdefghi]|A=abcdefghi|"
    row = [
        USER,
        _calls(_call("f"), _call("g", "call00001")),
        _result("B", "call00001"),
        _result("A"),
    ]
    assert _render(EXACT, row) == "Q|[call00002][call00001]|B=call00001|A=call00002|"
    row = [USER, _calls(_call("f", "call_longer_id")), _result("A", "call_longer_id")]
    assert _render(AT_LEAST, row) == "Q|[call_longer_id]|A=call_longer_id|"


def test_a_result_that_fits_no_call_still_stops():
    with pytest.raises(Exception, match = "length 9"):
        _render(EXACT, [USER, _calls(_call("f", "c1")), _result("A", "c9")])
    # One result for two calls does not say whose it is.
    with pytest.raises(Exception, match = "length 9"):
        _render(EXACT, [USER, _calls(_call("f", "c1"), _call("g", "c2")), _result("A")])


def test_an_empty_call_list_is_no_call():
    row = [USER, {"role": "assistant", "content": "A", "tool_calls": []}]
    assert _render(EXACT, row) == "Q|A|"


@pytest.mark.parametrize("content", [{}, {"content": None}], ids = ["missing", "null"])
def test_a_call_without_content_renders(content):
    call = {"role": "assistant", "tool_calls": [_call("f", "abcdefghi")], **content}
    row = [USER, call, _result("A", "abcdefghi")]
    assert _render(AT_LEAST, row) == "Q|[abcdefghi]|A=abcdefghi|"


@pytest.mark.parametrize("count", [0, 1, 2])
def test_calls_in_a_numpy_array_do_not_stop(count):
    from unsloth.import_fixes import _with_nine_character_call_ids, _without_null_tool_fields

    calls = pytest.importorskip("numpy").empty(count, dtype = object)
    turn = {"role": "assistant", "content": "", "tool_calls": calls}
    [[cleaned]] = _without_null_tool_fields([[turn]])
    assert cleaned["tool_calls"] is calls
    [with_ids] = _with_nine_character_call_ids([turn], True)
    assert with_ids["tool_calls"] is calls


def test_other_templates_get_the_ids_of_the_data():
    row = [USER, _calls(_call("f", "c1")), _result("A", "c1")]
    assert _render(NO_CHECK, row) == "Q|[c1]|A=c1|"
