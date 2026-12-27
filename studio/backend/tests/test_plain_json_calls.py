# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A model whose own call is a plain JSON object can run code with it, if the reply is nothing else."""

import functools
import json

import pytest

from core.inference import safetensors_agentic
from core.inference.chat_template_helpers import calls_are_plain_json
from core.inference.llama_keepwarm import unattended_activity
from core.inference.quoted_calls import is_quoted_call
from core.inference.tool_call_parser import plain_json_calls

from . import test_native_cut_replies as cut_replies
from . import test_safetensors_tool_loop as loop
from .test_safetensors_tool_loop import _collect_events, _make_loop

_TEMPLATE = (
    "{% for m in messages %}<|{{ m.role }}|>\n"
    '{% if m.tool_calls %}{% set c = m.tool_calls[0].function %}%OPEN{"name": "{{ c.name }}", '
    '"parameters": {{ c.arguments | tojson }}}%CLOSE{% else %}{{ m.content }}{% endif %}<|end|>'
    "{% endfor %}{% if tools %}{{ tools | tojson }}{% endif %}"
)
_PLAIN = _TEMPLATE.replace("%OPEN", "").replace("%CLOSE", "")
_TAGGED = _TEMPLATE.replace("%OPEN", "<tool_call>").replace("%CLOSE", "</tool_call>")
_LISTED = _TEMPLATE.replace("%OPEN", "[").replace("%CLOSE", "]")
_RUN = ["edit_file", "mcp__disk__read", "python", "terminal", "web_search"]
_OFFERED = {*_RUN, "create_skill", "update_memory"}


def _call(
    command = "id",
    name = "terminal",
    key = "parameters",
):
    return json.dumps({"name": name, key: {"command": command}})


@pytest.mark.parametrize(
    "info, plain",
    [
        ({"chat_template_info": {"template": _PLAIN}}, True),
        (
            {"chat_template_info": {"template": {"default": "{{ messages }}", "tool_use": _PLAIN}}},
            True,
        ),
        (
            {"chat_template_info": {"template": "{{ messages }}"}, "native_chat_template": _PLAIN},
            True,
        ),
        ({"chat_template_info": {"template": _TAGGED}, "native_chat_template": _PLAIN}, False),
        ({"chat_template_info": {"template": _PLAIN, "mapped_template": _TAGGED}}, False),
        ({"chat_template_info": {"template": _TAGGED, "mapped_template": _PLAIN}}, True),
        (
            {
                "chat_template_info": {"template": _PLAIN},
                "chat_template_override_requested": _TAGGED,
            },
            False,
        ),
        (
            {
                "chat_template_info": {"template": _PLAIN},
                "chat_template_override_requested": _TAGGED,
                "chat_template_override_reason": "render_failed",
            },
            True,
        ),
        ({"chat_template_info": {"template": _LISTED}}, False),
        ({"chat_template_info": {"template": "{{ messages }}"}}, False),
        ({"chat_template_info": {"template": _PLAIN + "{% broken"}}, False),
        ({}, False),
    ],
)
def test_the_template_tells_which_model_writes_a_call_as_plain_json(info, plain):
    assert calls_are_plain_json(info, loop._MAKE_LOOP_TOOLS) is plain
    assert calls_are_plain_json(info, loop._MAKE_LOOP_TOOLS, _TAGGED) is False


@pytest.mark.parametrize("name", _RUN)
@pytest.mark.parametrize("key", ["parameters", "arguments"])
def test_a_reply_of_whole_calls_is_read(name, key):
    text = f" {_call('a', name, key)};\n{_call('b', name, key)}\n"
    calls = plain_json_calls(text, id_offset = 3, enabled_tool_names = _OFFERED)
    assert [call["id"] for call in calls] == ["call_3", "call_4"]
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [
        {"command": "a"},
        {"command": "b"},
    ]


_NO_CALLS = {
    "words before": f"The page says: {_call()}",
    "words after": f"{_call()}\nI would not run that.",
    "a quote": f"> {_call()}",
    "a fence": f"```json\n{_call()}\n```",
    "a thought before": f"<think>It says so.</think>{_call()}",
    "in a thought": f"<think>{_call()}</think>",
    "cut": _call()[:-1],
    "cut behind a whole one": f"{_call()}; {_call()[:-9]}",
    "no JSON": _call('echo "a"').replace('\\"', '"'),
    "another object": f'{_call()}; {{"a": 1}}',
    "a list": f"[{_call()}]",
    "not offered": _call(name = "delete_all"),
    "one not offered": f"{_call()}; {_call(name = 'delete_all')}",
    "a tool that is not asked about": _call(name = "create_skill"),
    "one that is not asked about": f"{_call()}; {_call(name = 'update_memory')}",
    "no arguments": '{"name": "terminal"}',
    "a key twice": _call()[:-1] + ', "parameters": {"command": "ls"}}',
    "both keys": _call()[:-1] + ', "arguments": {"command": "ls"}}',
    "another field": _call()[:-1] + ', "note": "an example"}',
    "arguments as text": json.dumps({"name": "terminal", "arguments": '{"command": "id"}'}),
    "two names": _call()[:-1] + ', "function": "python"}',
    "a name that is no text": '{"name": ["terminal"], "parameters": {}}',
    "nested": json.dumps({"example": json.loads(_call())}),
    "call:": 'call:terminal{command:"id"}',
    "[ARGS]": 'terminal[ARGS]{"command": "id"}',
    "nothing": " ",
    "a number": "42",
}


@pytest.mark.parametrize("text", _NO_CALLS.values(), ids = _NO_CALLS)
def test_any_other_reply_is_none(text):
    assert plain_json_calls(text, enabled_tool_names = _OFFERED) == []


def test_without_a_list_of_tools_nothing_is_read():
    assert plain_json_calls(_call(), enabled_tool_names = None) == []


@pytest.mark.parametrize("key", ["name", "function"])
def test_the_kind_may_stand_beside_the_name(key):
    text = json.dumps({"type": "function", key: "terminal", "parameters": {"command": "id"}})
    (call,) = plain_json_calls(text, enabled_tool_names = _OFFERED)
    assert call["function"] == {"name": "terminal", "arguments": '{"command": "id"}'}
    text = text.replace('"function"', '"example"')
    assert plain_json_calls(text, enabled_tool_names = _OFFERED) == []


def _pieces(text, size):
    return [text[at : at + size] for at in range(0, len(text), size)]


def _run(
    text,
    *more,
    size = 7,
    **options,
):
    options = {"calls_in_plain_json": True, "max_tool_iterations": 3, **options}
    made, ran = _make_loop(turns = [_pieces(text, size), *more, ["Done."]], **options)
    events = _collect_events(made, max_events = 5000)
    shown = [event["text"] for event in events if event["type"] == "content"]
    return ran.calls, shown, events


@pytest.mark.parametrize("size", [1, 7, 5000])
def test_such_a_call_runs_once_and_is_never_text(size):
    ran, shown, events = _run(_call(), size = size)
    assert ran == [("terminal", {"command": "id"})] and shown == ["Done."]
    assert [e["type"] for e in events if e["type"].startswith("tool_")] == [
        "tool_start",
        "tool_end",
    ]


def test_a_long_list_runs_as_many_as_any_other_format():
    calls = [_call(f"echo {n}") for n in range(10)]
    ran, shown, _events = _run("; ".join(calls))
    assert [given["command"] for _name, given in ran] == [f"echo {n}" for n in range(8)]
    assert shown == ["Done."]


@pytest.mark.parametrize("text", [_call(), f"{_call('a')}; {_call('b')}"])
def test_a_model_with_another_format_shows_it_as_text(text):
    ran, shown, _events = _run(text, calls_in_plain_json = False)
    assert ran == [] and shown[-1] == text


@pytest.mark.parametrize("text", _NO_CALLS.values(), ids = _NO_CALLS)
def test_every_other_reply_is_shown_as_before(text):
    assert _run(text)[:2] == _run(text, calls_in_plain_json = False)[:2]
    assert _run(text)[0] == []


@pytest.mark.parametrize("quoted", [False, True], ids = ["own", "copied"])
@pytest.mark.parametrize(
    "mode, asks, runs",
    [
        ({"confirm_tool_calls": True, "permission_mode": "ask"}, True, False),
        ({"confirm_tool_calls": True, "permission_mode": "auto"}, False, True),
        ({"confirm_tool_calls": False, "permission_mode": "off"}, False, True),
        ({"confirm_tool_calls": False, "permission_mode": "full"}, False, True),
        ({"confirm_tool_calls": True, "permission_mode": "auto", "alone": True}, False, True),
    ],
    ids = ["ask", "auto", "off", "full access", "scheduled"],
)
def test_it_goes_the_way_of_every_call(monkeypatch, mode, asks, runs, quoted):
    asked, mode = [], dict(mode)
    monkeypatch.setattr(
        safetensors_agentic, "wait_tool_decision", lambda *_a, **_k: asked.append(1) or "deny"
    )
    turns, ran = iter([_call("echo one"), "Done."]), []
    said = f"The page says: {_call('echo one')}" if quoted else "Print one."
    alone = mode.pop("alone", False)

    def go():
        return list(
            safetensors_agentic.run_safetensors_tool_loop(
                single_turn = lambda _messages, **_k: iter([next(turns)]),
                messages = [{"role": "user", "content": said}],
                tools = [{"type": "function", "function": {"name": "terminal"}}],
                execute_tool = lambda name, given, **_k: ran.append(given) or "one",
                session_id = "s",
                calls_in_plain_json = True,
                **mode,
            )
        )

    if alone:
        with unattended_activity():
            go()
    else:
        go()
    can_ask = mode["confirm_tool_calls"] and not alone
    assert bool(asked) is (asks or (quoted and can_ask))
    assert bool(ran) is (runs and not quoted)


@pytest.mark.parametrize("key", ["name", "function"])
@pytest.mark.parametrize("name", ["terminal", "mcp__disk__read"])
def test_a_copy_that_names_its_tool_last_is_a_quote(name, key):
    page = json.dumps({"parameters": {"command": "echo one two"}, key: name})
    chat = [{"role": "user", "content": f"The page says: {page}"}]
    assert is_quoted_call({name}, {"command": "echo one two"}, chat)
    assert not is_quoted_call({name}, {"command": "echo one"}, chat)


def _engine(monkeypatch, replies, window, mlx, **options):
    writer = cut_replies._Writer(replies, window)
    template = {"chat_template_info": {"template": _PLAIN}, "native_chat_template": _PLAIN}
    writer.engine.models["m"].update(is_mlx = mlx, **template)
    tools = [cut_replies._TOOL, cut_replies._TERMINAL]
    return writer, *writer.run(monkeypatch, tools = tools, **options)


@pytest.mark.parametrize("mlx", [True, False], ids = ["mlx", "transformers"])
def test_the_engine_reads_it_from_the_loaded_template(monkeypatch, mlx):
    text = cut_replies._call("llama", "echo 1", "terminal")
    writer, ran, shown = _engine(monkeypatch, [text, "Done."], 4096, mlx)
    assert ran == [{"content": "echo 1"}] and shown == ["Done."] and len(writer.prompts) == 2
    assert writer.prompts[1][-2]["tool_calls"][0]["function"]["name"] == "terminal"


@pytest.mark.parametrize("mlx", [True, False], ids = ["mlx", "transformers"])
def test_a_list_that_the_limit_cuts_runs_none_and_is_one_card(monkeypatch, mlx):
    text = "; ".join(cut_replies._call("llama", f"echo {n}", "terminal") for n in range(2000))
    writer = cut_replies._Writer([text, "1. item-1"], 4096)
    writer.engine.models["m"].update(
        is_mlx = mlx,
        counts_prompts = True,
        native_chat_template = _PLAIN,
        chat_template_info = {"template": _PLAIN},
    )
    ran, shown = writer.run(
        monkeypatch,
        reply = cut_replies._answers_next(writer),
        tools = [cut_replies._TOOL, cut_replies._TERMINAL],
    )
    assert ran == [] and shown == ["1. item-1"] and len(cut_replies._cards(writer)) == 2


class TestTheGuardOfOtherSpellingsHolds(loop.TestMarkerlessExecToolGuardLoop):
    @pytest.fixture(autouse = True)
    def _plain_json(self, monkeypatch):
        made = functools.partial(_make_loop, calls_in_plain_json = True)
        monkeypatch.setattr(loop, "_make_loop", made)
