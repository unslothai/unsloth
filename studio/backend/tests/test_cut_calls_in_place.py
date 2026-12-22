# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool call the window cut off goes on where it stopped, in the model's own words."""

import json
import sys
from pathlib import Path

import pytest

from core.inference import cut_calls, llama_cpp, tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut_calls import _ANSWER, _QUESTION, _count, _reply, _run
from test_length_truncated_reasoning_continuation import _done, _finish, _sse, _usage

_PAGE = "".join(f'<p class="n{n}">row {n} \u2600 \\ done</p>\n' for n in range(600))
_EDIT = {"path": "page.html", "edits": [{"old_string": "", "new_string": _PAGE}]}


def _tagged(calls):
    return "".join(
        f"\n\n<tool_call>\n<function={call['function']['name']}>\n"
        + "".join(
            f"<parameter={key}>\n"
            f"{value if isinstance(value, str) else json.dumps(value, ensure_ascii = False)}"
            "\n</parameter>\n"
            for key, value in json.loads(call["function"]["arguments"]).items()
        )
        + "</function>\n</tool_call>"
        for call in calls
    )


def _json_block(calls):
    return "".join(
        '\n<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>'
        % (
            call["function"]["name"],
            json.dumps(json.loads(call["function"]["arguments"]), ensure_ascii = False),
        )
        for call in calls
    )


def _gemma(calls):
    def _value(value):
        if isinstance(value, str):
            return f'<|"|>{value}<|"|>'
        if isinstance(value, list):
            return "[" + ",".join(map(_value, value)) + "]"
        return "{" + ",".join(f"{key}:{_value(item)}" for key, item in value.items()) + "}"

    return "".join(
        f"<|tool_call>call:{call['function']['name']}"
        f"{_value(json.loads(call['function']['arguments']))}<tool_call|>"
        for call in calls
    )


_FORMATS = {"tagged": _tagged, "json": _json_block, "gemma": _gemma}


def _server(write, refuses = False):
    """The template of one model, as llama-server's /apply-template renders it."""

    def _post(_self, path, body):
        if path != "/apply-template" or (refuses and body.get("continue_final_message")):
            return None
        _question, last, *results = body["messages"]
        calls = last.get("tool_calls") or []
        assert body["add_generation_prompt"] is False
        # The server answers 400 to a prompt that would end in an assistant message with calls.
        assert [result["tool_call_id"] for result in results] == [call["id"] for call in calls]
        assert not calls or not body.get("continue_final_message")
        prompt = f"<|user|>x<|assistant|>{last['content']}{write(calls)}"
        return {"prompt": prompt + ("<|end|><|tool|>ok<|end|>" * len(results))}

    return _post


@pytest.fixture(autouse = True)
def _one_format(monkeypatch):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_resumes_thoughts", True, raising = False)
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_llama_post_json", _server(_tagged))


def _pieces(
    name,
    arguments,
    cuts,
    *,
    tokens = 1800,
    thought = "",
    text = "",
    size = 97,
):
    """The replies that write one call, cut at these places, as the server streams them."""
    streams, start = [], 0
    for end in [*cuts, len(arguments)]:
        lines = [_sse({"reasoning_content": thought})] if thought and not start else []
        lines += [_sse({"content": text})] if text and not start else []
        # A request that goes on with a call names it once more, under an id of its own.
        head = {"index": 0, "id": f"srv{start}", "type": "function"}
        lines.append(_sse({"tool_calls": [{**head, "function": {"name": name, "arguments": ""}}]}))
        for at in range(start, end, size):
            piece = {"index": 0, "function": {"arguments": arguments[at : min(at + size, end)]}}
            lines.append(_sse({"tool_calls": [piece]}))
        done = end == len(arguments)
        lines += [_finish("tool_calls" if done else "length"), _usage(tokens), _done()]
        streams.append(lines)
        start = len(cut_calls._at_rest(arguments[:end]))
    return streams


def _open_text(payload):
    last = payload["messages"][-1]
    assert payload["continue_final_message"] is True and payload["add_generation_prompt"] is False
    assert last["role"] == "assistant" and not last.get("tool_calls")
    return last["content"]


@pytest.mark.parametrize("name", _FORMATS)
@pytest.mark.parametrize("saved", [False, True], ids = ["temporary", "saved"])
def test_the_call_goes_on_where_it_stopped(monkeypatch, tmp_path, name, saved):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_llama_post_json", _server(_FORMATS[name]))
    if saved:
        monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    raw = json.dumps(_EDIT, ensure_ascii = False)
    cuts = [5000, 9001, 13002, 17003]
    ran = []
    payloads, events = _run(
        monkeypatch,
        tmp_path,
        [*_pieces("edit_file", raw, cuts), _ANSWER],
        offered = (tools.EDIT_FILE_TOOL, tools.TERMINAL_TOOL),
        ran = ran,
        thread_id = "t" if saved else None,
    )
    # Written once, whole, and the model was told nothing at all.
    assert ran == [_EDIT]
    for payload, cut in zip(payloads[1:], cuts):
        shown = _open_text(payload)
        assert payload["messages"][:-1] == payloads[0]["messages"]
        opening = _FORMATS[name](
            [{"function": {"name": "edit_file", "arguments": json.dumps({**_EDIT, "edits": []})}}]
        )
        assert shown.startswith(opening.lstrip()[:20]) and "page.html" in shown
        # It ends exactly where the arguments kept so far end.
        kept = json.loads(cut_calls._at_rest(raw[:cut]) + '"}]}')["edits"][0]["new_string"]
        end = kept[-60:] if name == "gemma" else json.dumps(kept[-60:], ensure_ascii = False)[1:-1]
        assert shown.endswith(end)
        assert _count(payload["messages"], None, payload["tools"]) < 4096 * 3 // 4
    assert events[-1]["finish_reason"] == "stop"


def test_the_chat_shows_one_card_that_keeps_filling(monkeypatch, tmp_path):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    streams = [*_pieces("terminal", raw, [4000, 9000]), _ANSWER]
    _, events = _run(monkeypatch, tmp_path, streams, ran = [])
    cards = [event for event in events if event["type"] in ("tool_start", "tool_end")]
    assert {event["tool_call_id"] for event in cards} == {"srv0"}
    assert [event["type"] for event in cards].count("tool_end") == 1
    assert cards[-1]["result"] == "ok"
    shown = "".join(event["text"] for event in events if event["type"] == "tool_args")
    assert shown == raw
    starts = [event["arguments"] for event in cards if event["type"] == "tool_start"]
    assert starts == [{}, json.loads(raw)]


def test_what_stood_before_the_call_stays_with_it(monkeypatch, tmp_path):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    thought = "The page needs six hundred rows. " * 3
    streams = _pieces("terminal", raw, [4000, 9000], thought = thought, text = "Writing it now.")
    payloads, _ = _run(monkeypatch, tmp_path, [*streams, _ANSWER], ran = [], window = 32768)
    for payload in payloads[1:3]:
        assert _open_text(payload).startswith("Writing it now.\n\n<tool_call>")
        assert payload["messages"][-1]["reasoning_content"] == thought.strip()
    question, turn, result = payloads[3]["messages"][-3:]
    assert "continue_final_message" not in payloads[3]
    assert (question["role"], turn["role"], result["role"]) == ("user", "assistant", "tool")
    assert turn["content"] == "Writing it now." and turn["reasoning_content"] == thought.strip()
    assert [json.loads(c["function"]["arguments"]) for c in turn["tool_calls"]] == [json.loads(raw)]


def test_a_finished_call_before_it_runs_once_with_it(monkeypatch, tmp_path):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    first, second = _pieces("terminal", raw, [4000])

    def _second(lines):
        return [line.replace('"index": 0', '"index": 1') for line in lines]

    listing = {
        "index": 0,
        "id": "ls",
        "type": "function",
        "function": {"name": "terminal", "arguments": '{"command":"ls"}'},
    }
    again = {**listing, "id": "other", "function": {"name": "terminal", "arguments": ""}}
    ran = []
    payloads, _ = _run(
        monkeypatch,
        tmp_path,
        [
            [_sse({"tool_calls": [listing]}), *_second(first)],
            [_sse({"tool_calls": [again]}), *_second(second)],
            _ANSWER,
        ],
        ran = ran,
    )
    assert _open_text(payloads[1]).count("<tool_call>") == 2
    assert ran == [{"command": "ls"}, json.loads(raw)]


@pytest.mark.parametrize("problem", ["no template", "refused", "key", "rejected"])
def test_the_note_is_left_where_the_server_cannot_go_on(monkeypatch, tmp_path, problem):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    post = {"no template": lambda *_: None, "refused": _server(_tagged, refuses = True)}
    if problem in post:
        monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_llama_post_json", post[problem])
    cut = '{"command": "ls", "wor' if problem == "key" else raw[:5000]
    streams = [_reply("terminal", cut, "length")]
    if problem == "rejected":
        error = {
            "error": {
                "code": 500,
                "message": "The model produced output that does not match the expected peg format",
                "type": "server_error",
            }
        }
        streams.append([f"data: {json.dumps(error)}\n"])
    done = _reply("terminal", '{"command":"ls"}', "tool_calls", "call_2")
    ran = []
    payloads, events = _run(monkeypatch, tmp_path, [*streams, done, _ANSWER], ran = ran)
    assert ran == [{"command": "ls"}] and events[-1]["finish_reason"] == "stop"
    noted = payloads[len(streams)]
    assert "continue_final_message" not in noted
    assert noted["messages"][-1]["content"].startswith("This call did not run")
    assert not any(message.get("content") == _QUESTION for message in noted["messages"][1:])


def test_a_call_that_repeats_itself_is_not_taken_up_again(monkeypatch, tmp_path):
    raw = json.dumps({"command": "echo start\n" + "echo the same line again\n" * 400})
    payloads, _ = _run(
        monkeypatch, tmp_path, [_reply("terminal", raw[:9000], "length"), _ANSWER], ran = []
    )
    assert payloads[1]["messages"][-1]["role"] == "tool"


@pytest.mark.parametrize(
    "text, kept",
    [
        ('{"a": "x\\n  \\n', '{"a": "x'),
        ('{"a": "x\\\\n', '{"a": "x\\\\n'),
        ('{"a": "x\\\\\\n', '{"a": "x\\\\'),
        ('{"a": "x\\ud83d', '{"a": "x'),
        ('{"a": "x\\ud83d\\ude00', '{"a": "x\\ud83d\\ude00'),
        ('{"a": "x\\u26', '{"a": "x'),
        ('{"a": "x\\', '{"a": "x'),
    ],
)
def test_arguments_end_at_the_last_thing_written(text, kept):
    assert cut_calls._at_rest(text) == kept
