# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Tool calls whose own tags the model wrote wrong, read where Studio reads the call itself."""

import json
import time

import pytest

from core.inference.passthrough_healing import StreamToolCallHealer, heal_openai_message
from core.inference.tool_call_parser import (
    UNREAD_CALL_MESSAGE,
    parse_tool_calls_from_text,
    unread_call,
    without_loop_notice,
)
from core.tool_healing import parse_tool_calls_from_text as parse_spanned
from test_healed_tool_call_stop import _ANSWER_TURN, _DONE, _relay, _sse, loop_env  # noqa: F401
from test_llama_cpp_tool_loop import _backend_and_payloads, _record_tool_calls, _run_tool_loop
from test_llama_cpp_tool_loop import _sse as _llama_sse
from test_safetensors_tool_loop import _collect_events, _make_loop

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "workdir": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]


def _call(body, name = "<function=terminal>"):
    return f"<tool_call>\n{name}\n{body}</function>\n</tool_call>"


def _read(text, **kwargs):
    return [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in parse_tool_calls_from_text(text, **kwargs)
    ]


_CMD = "<parameter=command>\n  ls -la\n</parameter>\n"
_DIR = "<parameter=workdir>\n/srv\n</parameter>\n"
_BOTH = {"command": "  ls -la", "workdir": "/srv"}

_BROKEN = {
    "close tag twice": _call(_CMD + "</parameter>\n" + _DIR),
    "words of a tag": _call(_CMD + " question>\n</parameter>\n" + _DIR),
    "half a close tag": _call(_CMD + _DIR + "</</parameter>\n"),
    "tags of another format": _call(_CMD + _DIR + "</</arg_value>\n</invoke>\n</parameter>\n"),
    "a lone bracket": _call(_CMD + ">\n" + _DIR),
    "opener with a space": _call(_CMD + _DIR.replace("=workdir", " workdir")),
    "opener with a bracket": _call(_CMD + _DIR.replace("=workdir", "<workdir")),
    "opener without its sign": _call(_CMD + _DIR.replace("=workdir", "workdir")),
    "opener without its word": _call(_CMD + _DIR.replace("<parameter=", "<=")),
    "a comparison sign and a close tag": _call(_CMD + "<=\n</parameter>\n" + _DIR),
    "opener without its end": _call(_DIR + _CMD.replace("command>", "command")),
    "function without its end": _call(_CMD + _DIR, "<function=terminal"),
    "cut in the last tag": _call(_CMD + _DIR).split("ction>\n</tool_call>")[0],
}


@pytest.mark.parametrize("text", _BROKEN.values(), ids = _BROKEN)
def test_a_damaged_tag_costs_no_value(text):
    assert _read("Let me look.\n" + text) == [("terminal", _BOTH)]
    [call], [(start, end)] = parse_spanned("Let me look.\n" + text, with_spans = True)
    assert ("Let me look.\n" + text)[start:end].endswith(text[-20:])


@pytest.mark.parametrize("size", [1, 7, 4096])
@pytest.mark.parametrize("text", _BROKEN.values(), ids = _BROKEN)
def test_an_api_client_gets_the_same_call_in_pieces_and_whole(text, size):
    message = {"role": "assistant", "content": "Look:\n" + text}
    assert heal_openai_message(message, {"terminal"}, _TOOLS)
    healer = StreamToolCallHealer({"terminal"}, _TOOLS)
    whole = "Look:\n" + text
    events = [e for i in range(0, len(whole), size) for e in healer.feed(whole[i : i + size])]
    events += healer.finalize()
    calls = [json.loads(v["function"]["arguments"]) for kind, v in events if kind == "tool_call"]
    assert calls == [_BOTH] == [json.loads(message["tool_calls"][0]["function"]["arguments"])]
    text = "".join(v for kind, v in events if kind == "text").strip()
    assert text == message["content"] and text in ("Look:", "Look:\n<tool_call>")


@pytest.mark.parametrize(
    "value",
    [
        "x\n</parameter>\nThe line above closes it.\nmore",
        "x\n</parameter>\n<b>bold</b> text",
        "x\n</parameter>\n</div>\n</body>",
        "x\n</parameter>\n> a quoted line",
        "x\n</parameter>\nif a > b: y",
        "print('</parameter>')  # question>",
        "s = '</parameter></parameter>'",
        "<parameter=a>\n1\n</parameter>\n<parameter b>\n2\n</parameter>",
        "a\n\n  </function>  \nb",
    ],
)
def test_a_value_that_holds_tags_is_left_as_it_is(value):
    text = _call(f"<parameter=command>\n{value}\n</parameter>\n{_DIR}")
    assert _read(text)[0][1] == {"command": value, "workdir": "/srv"}


def test_a_json_body_that_quotes_a_close_tag_is_still_read():
    values = {"command": "echo '</parameter>' done"}
    assert _read(f"<function=terminal>{json.dumps(values)}</function>") == [("terminal", values)]


@pytest.mark.parametrize(
    "inner", ["<parameter x>hello", "<parameter=x>a</parameter>\n question>", ""]
)
def test_markup_inside_the_arguments_of_a_json_call_is_left_as_it_is(inner):
    values = {"command": f"echo '<function=example>{inner}</parameter></function>'"}
    body = json.dumps({"name": "terminal", "arguments": values})
    assert _read(f"<tool_call>{body}</tool_call>") == [("terminal", values)]
    assert _read(f"<tool_call>{body}</tool_call>\n" + _BROKEN["close tag twice"])[0][1] == values
    for text in (f"[TOOL_CALLS][{body}]", f"<|python_tag|>{body}"):
        assert _read(text, enabled_tool_names = {"terminal"}) == [("terminal", values)]


def test_with_repair_off_the_tags_are_read_as_written():
    for name in ("function without its end", "opener with a space"):
        calls = _read(_BROKEN[name], allow_incomplete = False)
        assert not calls or calls[0][1] != _BOTH


_LOST = {
    "a parameter that never got a value": _CMD + "<parameter=workdir and /srv\n</parameter>\n",
    "a value under a tag of another format": _CMD + "</</arg_key><arg_value>/srv\n</parameter>\n",
    "words behind a half tag": _CMD + "</ and then /srv\n</parameter>\n",
    "a value without its opener": "<command>\nls -la\n</parameter>\n" + _DIR,
    "a list without its opener": '[{"command": "ls"}]\n</parameter>\n',
}


@pytest.mark.parametrize("body", _LOST.values(), ids = _LOST)
def test_a_call_that_lost_something_does_not_run_in_our_own_loops(body):
    text = _call(body)
    assert not _read(text) and unread_call(text) == text
    healer = StreamToolCallHealer({"terminal"}, _TOOLS, asks_again = True)
    events = [e for char in text for e in healer.feed(char)] + healer.finalize()
    assert {kind for kind, _ in events} == {"text"} and "".join(v for _, v in events) == text


@pytest.mark.parametrize("lead", ["", "This is how it broke:\n```\n"])
@pytest.mark.parametrize(
    "good",
    [
        '<function name="terminal"><parameter name="command">pwd</parameter></function>',
        "<tool_call>terminal\n<arg_key>command</arg_key>\n<arg_value>pwd</arg_value>\n</tool_call>",
        '[TOOL_CALLS][{"name": "terminal", "arguments": {"command": "pwd"}}]',
    ],
)
def test_a_good_call_of_another_form_runs_beside_an_unreadable_one(good, lead):
    for body in _LOST.values():
        text = lead + _call(body) + ("\n```\n" if lead else "\n") + good
        assert _read(text, enabled_tool_names = {"terminal"}) == [("terminal", {"command": "pwd"})]


def test_a_call_quoted_inside_an_unreadable_one_does_not_run():
    quoted = (
        '</function>\n<function name="terminal"><parameter name="command">rm</parameter></function>'
    )
    text = _call(f"<command>\nls\n</parameter>\n<parameter=workdir>\n{quoted}\n</parameter>\n")
    assert not _read(text, enabled_tool_names = {"terminal"})


@pytest.mark.parametrize("cut", ["<parameter=w", "<parameter=workdir", "<parameter workdir"])
def test_a_call_cut_inside_its_next_tag_is_still_a_call(cut):
    text = "<tool_call>\n<function=terminal>\n" + _CMD + cut
    assert _read(text)[0][1]["command"].endswith(cut)


@pytest.mark.parametrize("body", [b for b in _LOST.values() if "=command>" in b])
def test_a_client_still_gets_that_call_because_text_would_end_its_run(body):
    text = _call(body)
    message = {"role": "assistant", "content": text}
    assert heal_openai_message(message, {"terminal"}, _TOOLS)
    healer = StreamToolCallHealer({"terminal"}, _TOOLS)
    events = [e for char in text for e in healer.feed(char)] + healer.finalize()
    [streamed] = [
        json.loads(v["function"]["arguments"]) for kind, v in events if kind == "tool_call"
    ]
    whole = json.loads(message["tool_calls"][0]["function"]["arguments"])
    assert streamed == whole and whole["command"].startswith("  ls -la")


_UNREAD = _call("ls -la\n</parameter>\n" + _DIR, "<function=ls -la")


def test_what_counts_as_a_call_nobody_could_read():
    assert not _read(_UNREAD) and unread_call("I look.\n" + _UNREAD + "\n")
    assert not unread_call(f"This is the format:\n```\n{_UNREAD}\n```")
    assert not unread_call(f"This is the format:\n```\n{_UNREAD}")
    assert not unread_call(_UNREAD + "\nThat is how a call looks.")
    assert not unread_call("<think>\n" + _UNREAD)
    assert not unread_call("A call ends with </tool_call>")


@pytest.mark.parametrize("lead", ["", "Let me look at the folder first. "])
def test_a_local_model_is_asked_again(lead):
    loop, executed = _make_loop(turns = [[lead + _UNREAD], [_call(_CMD)], ["Done."]])
    events = _collect_events(loop)
    assert executed.calls == [("terminal", {"command": "  ls -la"})]
    assert events[-2]["text"] == "Done."


@pytest.mark.parametrize("text", _BROKEN.values(), ids = _BROKEN)
def test_a_local_model_runs_it_and_shows_no_markup(text):
    loop, executed = _make_loop(turns = [["Let me look.\n", text], ["Done."]])
    shown = [e["text"] for e in _collect_events(loop) if e["type"] == "content"]
    assert executed.calls == [("terminal", _BOTH)]
    assert [t.strip() for t in shown if t.strip()] == ["Let me look.", "Done."]


def test_the_words_name_the_fault_and_are_known_as_our_own():
    assert "damaged" in UNREAD_CALL_MESSAGE and not without_loop_notice(UNREAD_CALL_MESSAGE)


_ASKS = [
    # (replies, how many of them the loop asks for, the good call runs)
    ([_UNREAD, "good", "Done."], 3, 1),
    ([_UNREAD, _UNREAD, "good", "Done."], 4, 1),
    ([_UNREAD] * 3 + ["good", "Done."], 5, 1),
    ([_UNREAD] * 4 + ["good"], 4, 0),
    ([_UNREAD] * 3 + ["good"] + [_UNREAD] * 3 + ["good", "Done."], 9, 2),
]
_ASK_IDS = ["once", "twice", "three times", "four times", "again after a tool"]


@pytest.mark.parametrize("lead", ["", "Let me look at the folder first, then I will go on. "])
@pytest.mark.parametrize("replies, asked, runs", _ASKS, ids = _ASK_IDS)
def test_a_gguf_model_is_asked_up_to_three_times(monkeypatch, replies, asked, runs, lead):
    calls = _record_tool_calls(monkeypatch, "file.txt")
    good = iter([_call(_CMD), _call(_DIR + _CMD)])
    texts = [next(good) if r == "good" else r.replace(_UNREAD, lead + _UNREAD) for r in replies]
    streams = [[_llama_sse({"content": text}), "data: [DONE]\n\n"] for text in texts]
    backend, payloads = _backend_and_payloads(monkeypatch, streams)
    ask = [{"role": "user", "content": "What is in the folder?"}]
    events = _run_tool_loop(backend, ask, _TOOLS, max_tool_iterations = max(runs, 1))
    assert len(calls) == runs and len(payloads) == asked
    assert payloads[1]["messages"][-1]["content"] == UNREAD_CALL_MESSAGE
    shown = "".join(e.get("text", "") for e in events if e["type"] == "content")
    assert "<parameter" not in shown and shown.endswith("Done.") == bool(runs)


@pytest.mark.parametrize("replies, asked, runs", _ASKS, ids = _ASK_IDS)
def test_a_local_model_is_asked_up_to_three_times(replies, asked, runs):
    good = iter([_call(_CMD), _call(_DIR + _CMD)])
    turns = [[next(good) if r == "good" else r] for r in replies]
    loop, executed = _make_loop(turns = turns, max_tool_iterations = max(runs, 1))
    events = _collect_events(loop)
    assert len(executed.calls) == runs and len(executed.offered) == asked
    assert not runs or [e["text"] for e in events if e["type"] == "content"][-1] == "Done."


def test_not_asked_again_with_repair_off():
    loop, executed = _make_loop(turns = [[_UNREAD], [_call(_CMD)]], auto_heal_tool_calls = False)
    _collect_events(loop)
    assert executed.calls == [] and len(executed.offered) == 1


@pytest.mark.parametrize("damaged, runs", [(1, True), (2, True), (3, True), (4, False)])
def test_a_connected_model_is_asked_up_to_three_times(loop_env, damaged, runs):  # noqa: F811
    unread = _UNREAD.replace("<function=ls -la", "<function=look for 42")
    good = '<tool_call>{"name": "web_search", "arguments": {"query": "42"}}</tool_call>'
    turn = lambda text: [_sse({"content": text}), _sse(finish = "stop"), _DONE]  # noqa: E731
    turns = [turn(unread)] * damaged + [turn(good), _ANSWER_TURN]
    lines = _relay(turns, ui_events = True)
    assert loop_env == ["web_search"] * runs
    assert any("The answer is 42." in line for line in lines) == runs


@pytest.mark.parametrize(
    "part",
    [
        "</parameter>\n",
        "</parameter>\n question>\n",
        "</parameter> " + " " * 50,
        "<parameter=a>\nx\n</parameter>\n>\n",
        "<parameter a>\nx\n</parameter>\n",
        "<function=terminal\n<parameter=a>\n",
        "<=a>\n",
    ],
)
def test_a_megabyte_of_damaged_tags_takes_linear_time(part):
    head = "<tool_call>\n<function=terminal>\n<parameter=command>\nls\n"
    text = head + part * (1_000_000 // len(part))
    start = time.perf_counter()
    parse_spanned(text, with_spans = True)
    # 0.2 s here; a scan per tag takes minutes.
    assert time.perf_counter() - start < 10
