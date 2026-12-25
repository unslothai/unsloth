# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat with two replies in a row, or one that opens with a reply, works with a template that wants
user and assistant to alternate, and is not touched for any other."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.inference import llama_cpp
from core.inference.chat_template_helpers import (
    apply_chat_template_for_generation,
    compile_runtime_chat_template,
    turns_the_template_takes,
)

_FAMILIES = {
    name.split("/")[-1]: family["chat_template"]
    for name, family in json.loads(
        (Path(__file__).parent / "fixtures" / "chat_template_families.json").read_text("utf-8")
    ).items()
    if isinstance(family.get("chat_template"), str)
}
_STRICT = ("Ministral-3-3B-Instruct-2512", "gemma-3-270m-it", "mistral-7b-instruct-v0.3")
_CALLS = [
    {"id": "callcalla", "type": "function", "function": {"name": "look", "arguments": {"q": "x"}}}
]
_RESULT = {"role": "tool", "tool_call_id": "callcalla", "name": "look", "content": "RESULT"}


def _user(text):
    return {"role": "user", "content": text}


def _reply(text, **more):
    return {"role": "assistant", "content": text, **more}


_SYSTEM = {"role": "system", "content": "SYS"}
_CHATS = {
    "in a row": [_user("Q1"), _reply("A1"), _reply("A2"), _reply("A3"), _user("Q2")],
    "after a system turn": [_SYSTEM, _user("Q1"), _reply("A1"), _reply("A2"), _user("Q2")],
    "opens with a reply": [_SYSTEM, _reply("A1"), _user("Q1")],
    "opens with two": [_reply("A1"), _reply("A2"), _user("Q1")],
}


def _render(template, messages):
    return compile_runtime_chat_template(template, trim_blocks = True).render(
        messages = messages, bos_token = "<s>", eos_token = "</s>", add_generation_prompt = True
    )


@pytest.mark.parametrize("chat", _CHATS)
@pytest.mark.parametrize("family", _FAMILIES)
def test_every_family_renders_the_chat(family, chat):
    template, messages = _FAMILIES[family], _CHATS[chat]
    sent = turns_the_template_takes(messages, template)
    if family in _STRICT:
        with pytest.raises(ValueError, match = "(?i)alternate"):
            _render(template, messages)
        assert turns_the_template_takes(sent, template) is sent
    else:
        assert sent is messages
    prompt = _render(template, sent)
    places = [prompt.index(m["content"]) for m in messages if m["role"] != "system"]
    assert places == sorted(places)


@pytest.mark.parametrize("family", _FAMILIES)
def test_a_chat_that_alternates_is_the_same_object(family):
    messages = [_SYSTEM, _user("Q1"), _reply("A1"), _user("Q2")]
    assert turns_the_template_takes(messages, _FAMILIES[family]) is messages


@pytest.mark.parametrize("template", [None, "", "{% if %}", "{{ raise_exception('no') }}"])
def test_a_template_that_takes_neither_form_changes_nothing(template):
    messages = _CHATS["in a row"]
    assert turns_the_template_takes(messages, template) is messages


def test_thoughts_calls_and_results_stay():
    messages = [
        _user("Q1"),
        _reply("A1", reasoning_content = "T1"),
        _reply("A2", reasoning_content = "T2", tool_calls = _CALLS),
        _RESULT,
        _reply(None, reasoning_content = "T3"),
        _reply("A4"),
        _user("Q2"),
    ]
    before = json.dumps(messages)
    assert turns_the_template_takes(messages, _FAMILIES[_STRICT[0]]) == [
        _user("Q1"),
        _reply("A1\n\nA2", reasoning_content = "T1\n\nT2", tool_calls = _CALLS),
        _RESULT,
        _reply("A4", reasoning_content = "T3"),
        _user("Q2"),
    ]
    assert json.dumps(messages) == before


def test_a_reply_before_calls_is_kept_where_the_template_shows_only_the_calls():
    """mistral-7b-instruct-v0.3 drops the text of a turn with calls."""
    template = _FAMILIES[_STRICT[2]]
    messages = [
        _user("Q1"),
        _reply("A1"),
        _reply("", tool_calls = _CALLS),
        _RESULT,
        _reply("A2"),
        _reply("A3"),
        _user("Q2"),
    ]
    sent = turns_the_template_takes(messages, template)
    assert sent == [*messages[:2], _user(""), *messages[2:4], _reply("A2\n\nA3"), _user("Q2")]
    prompt = _render(template, sent)
    places = [prompt.index(text) for text in ("Q1", "A1", "look", "RESULT", "A2", "A3", "Q2")]
    assert places == sorted(places)


def test_an_empty_list_of_calls_is_not_a_missing_one():
    template = _FAMILIES[_STRICT[2]]
    taken = [_user("Q1"), _reply("", tool_calls = []), _reply("A1"), _user("Q2")]
    _render(template, taken)
    assert turns_the_template_takes(taken, template) is taken
    refused = [_user("Q1"), _reply("A1", tool_calls = []), _reply("A2", tool_calls = []), _user("Q2")]
    assert turns_the_template_takes(refused, template) == [
        _user("Q1"),
        _reply("A1\n\nA2"),
        _user("Q2"),
    ]


def test_a_shape_the_template_takes_today_is_left_alone():
    """Ministral skips a turn with calls when it checks the order."""
    messages = [_user("Q1"), _reply("A1"), _reply("", tool_calls = _CALLS), _RESULT]
    assert turns_the_template_takes(messages, _FAMILIES[_STRICT[0]]) is messages


@pytest.mark.parametrize("family", _STRICT)
def test_the_prompt_of_the_next_turn_begins_with_this_one(family):
    template, chat = _FAMILIES[family], _CHATS["in a row"]
    first = _render(template, turns_the_template_takes(chat, template))
    grown = [*chat, _reply("A4"), _user("Q3")]
    assert _render(template, turns_the_template_takes(grown, template)).startswith(first)


def test_the_gguf_request_and_its_count_send_the_same_turns(monkeypatch):
    backend = llama_cpp.LlamaCppBackend.__new__(llama_cpp.LlamaCppBackend)
    backend._chat_template, backend._chat_template_override = _FAMILIES[_STRICT[0]], None
    backend._api_key = None
    messages = _CHATS["in a row"]
    joined = [_user("Q1"), _reply("A1\n\nA2\n\nA3"), _user("Q2")]
    assert backend._countable_messages(messages) == joined

    class _Sent(Exception):
        pass

    class _Client:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def stream(self, _method, _url, *, json, **_kwargs):
            raise _Sent(json["messages"])

    monkeypatch.setattr(llama_cpp.httpx, "Client", _Client)
    monkeypatch.setattr(llama_cpp, "_local_ssl_context", lambda: None)
    with pytest.raises(_Sent) as sent:
        with backend._open_stream("http://x", {"messages": messages}, None):
            pass
    assert sent.value.args[0] == joined


def test_the_transformers_and_mlx_render_takes_the_chat():
    class _Tokenizer:
        chat_template = _FAMILIES["gemma-3-270m-it"]

        def apply_chat_template(
            self,
            messages,
            tokenize = False,
            add_generation_prompt = True,
        ):
            return _render(self.chat_template, messages)

    prompt = apply_chat_template_for_generation(_Tokenizer(), _CHATS["opens with two"])
    assert "A1\n\nA2" in prompt and prompt.index("A2") < prompt.index("Q1")


_RUN = [_user("Q1"), _reply("", tool_calls = _CALLS), _RESULT]
_REFUSED = {
    "after a tool result": ("Ministral-3-3B-Instruct-2512", "mistral-7b-instruct-v0.3"),
    "after a question without a reply": _STRICT,
    "after a notice": ("Ministral-3-3B-Instruct-2512", "mistral-7b-instruct-v0.3"),
}
_ASKED = {
    "after a tool result": [*_RUN, _user("Q2")],
    "after a question without a reply": [_user("Q1"), _reply("A1"), _user("NOTE"), _user("Q2")],
    "after a notice": [*_RUN, _user("NOTE"), _user("Q2")],
}


@pytest.mark.parametrize("chat", _ASKED)
@pytest.mark.parametrize("family", _FAMILIES)
def test_a_user_turn_that_follows_no_reply(family, chat):
    """The tool loop's notices, and the next question after a run or a question that got no reply."""
    template, messages = _FAMILIES[family], _ASKED[chat]
    sent = turns_the_template_takes(messages, template)
    if family not in _REFUSED[chat]:
        assert sent is messages
        return
    with pytest.raises(ValueError, match = "(?i)alternate"):
        _render(template, messages)
    prompt = _render(template, sent)
    places = [prompt.index(m["content"]) for m in messages if m["content"]]
    assert places == sorted(places)
    assert turns_the_template_takes(sent, template) is sent


@pytest.mark.parametrize("run", [_RUN, [_user("Q1"), _reply("A1"), _reply("A2"), *_RUN[1:]]])
@pytest.mark.parametrize("family", _REFUSED["after a tool result"])
def test_a_tool_run_goes_on_from_the_same_prompt(family, run):
    template = _FAMILIES[family]
    before, prompt, after = (
        _render(template, turns_the_template_takes(messages, template))
        for messages in (run, [*run, _user("NOTE")], [*run, _user("NOTE"), *_RUN[1:]])
    )
    assert prompt.startswith(before) and after.startswith(prompt)


@pytest.mark.parametrize("chat", _ASKED)
def test_the_transformers_and_mlx_render_takes_a_user_turn_that_follows_no_reply(chat):
    class _Tokenizer:
        chat_template = _FAMILIES["Ministral-3-3B-Instruct-2512"]

        def apply_chat_template(
            self,
            messages,
            tools = None,
            tokenize = False,
            add_generation_prompt = True,
        ):
            return _render(self.chat_template, messages)

    tools = [{"type": "function", "function": {"name": "look", "parameters": {}}}]
    prompt = apply_chat_template_for_generation(_Tokenizer(), _ASKED[chat], tools = tools)
    assert prompt.index("Q1") < prompt.index("Q2")
