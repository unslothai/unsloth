# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool call the window cut off goes on where it stopped, in the model's own words."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from core.inference import cut_calls, llama_cpp, tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut_calls import _saved
from test_cut_thoughts import _ANSWER, _QUESTION, _count, _reply, _run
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


def _own_message(calls):
    return "".join(
        f"<|end|><|assistant|> to=functions.{call['function']['name']}<|message|>"
        + json.dumps(json.loads(call["function"]["arguments"]), ensure_ascii = False)
        for call in calls
    )


def _bare_json(calls):
    return "".join(
        '{"name": "%s", "parameters": %s}'
        % (
            call["function"]["name"],
            json.dumps(json.loads(call["function"]["arguments"]), ensure_ascii = False),
        )
        for call in calls
    )


_FORMATS = {
    "tagged": _tagged,
    "json": _json_block,
    "gemma": _gemma,
    "own message": _own_message,
    "bare json": _bare_json,
}


def _server(write, refuses = False):
    """The template of one model, as llama-server's /apply-template renders it."""

    def _post(_self, path, body):
        if path != "/apply-template" or (refuses and body.get("continue_final_message")):
            return None
        _question, *reply = body["messages"]
        if not reply:
            return {"prompt": "<|user|>x<|end|><|assistant|>"}
        last, *results = reply
        calls = last.get("tool_calls") or []
        assert body["add_generation_prompt"] is False
        # The server answers 400 to a prompt that would end in an assistant message with calls.
        assert [result["tool_call_id"] for result in results] == [call["id"] for call in calls]
        assert not calls or not body.get("continue_final_message")
        text, asked = last["content"], "<|user|>x<|end|><|assistant|>"
        if write is _own_message and body.get("continue_final_message"):
            asked += f"<|thought|>{last.get('reasoning_content', '')}"
        answered = "<|end|><|tool|>ok<|end|>" * len(results)
        if write is _gemma:
            return {"prompt": asked + write(calls) + answered + text}
        if write is _bare_json and calls:
            text = ""
        return {"prompt": asked + text + write(calls) + answered}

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
    kept = cut_calls._at_rest,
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
        start = len(kept(arguments[:end]))
    return streams


def _open_text(payload):
    last = payload["messages"][-1]
    assert payload["continue_final_message"] is True and payload["add_generation_prompt"] is False
    assert last["role"] == "assistant" and not last.get("tool_calls")
    return last["content"] or last["reasoning_content"]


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
        # A call that is its own message follows the thought, not an answer.
        assert bool(payload["messages"][-1]["content"]) is (name != "own message")
        # It ends exactly where the arguments kept so far end.
        kept = json.loads(cut_calls._up_to_its_break(raw[:cut]) + '"}]}')["edits"][0]["new_string"]
        kept = kept.rstrip() if name == "gemma" else kept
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


def test_a_thought_stays_before_a_call_with_a_message_of_its_own(monkeypatch, tmp_path):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_llama_post_json", _server(_own_message))
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    thought = "The page needs six hundred rows."
    streams = [*_pieces("terminal", raw, [4000, 9000], thought = thought), _ANSWER]
    payloads, _ = _run(monkeypatch, tmp_path, streams, ran = [], window = 32768)
    for payload in payloads[1:3]:
        assert _open_text(payload).startswith(f"{thought}\n<|end|><|assistant|> to=functions.")
    turn = payloads[3]["messages"][-2]
    assert turn["reasoning_content"] == thought and not turn["content"]
    assert [json.loads(c["function"]["arguments"]) for c in turn["tool_calls"]] == [json.loads(raw)]


@pytest.mark.parametrize("brings", ["nothing", "text", "thought", "no arguments"])
def test_a_call_still_half_written_never_runs(monkeypatch, tmp_path, brings):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    first = _pieces("terminal", raw, [4000])[0]
    again = {"index": 0, "id": "new", "type": "function"}
    again["function"] = {"name": "terminal", "arguments": ""}
    delta = {
        "nothing": {},
        "text": {"content": "The page is fine."},
        "thought": {"reasoning_content": "The page is fine."},
        "no arguments": {"tool_calls": [again]},
    }[brings]
    second = [_sse(delta), _finish("stop"), _usage(9), _done()]
    ran = []
    payloads, _ = _run(monkeypatch, tmp_path, [first, second, _ANSWER], ran = ran)
    assert len(payloads) == 3 and ran == []
    assert payloads[2]["messages"][-1]["content"].startswith("This call did not run")
    assert "continue_final_message" not in payloads[2]


@pytest.mark.parametrize("problem", ["no template", "refused", "key", "rejected", "turned down"])
def test_the_note_is_left_where_the_server_cannot_go_on(monkeypatch, tmp_path, problem):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    post = {"no template": lambda *_: None, "refused": _server(_tagged, refuses = True)}
    if problem in post:
        monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_llama_post_json", post[problem])
    cut = '{"comm' if problem == "key" else raw[:5000]
    streams = [_reply("terminal", cut, "length")]
    if problem == "turned down":
        opens = llama_cpp.LlamaCppBackend._open_chat_stream_with_respawn_retry

        @contextmanager
        def _open(self, payload, *args, **kwargs):
            if payload.get("continue_final_message"):
                raise RuntimeError('llama-server returned 400: {"error": "no such grammar"}')
            with opens(self, payload, *args, **kwargs) as opened:
                yield opened

        monkeypatch.setattr(
            llama_cpp.LlamaCppBackend, "_open_chat_stream_with_respawn_retry", _open
        )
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
    payloads, events = _run(
        monkeypatch, tmp_path, [*streams, done, _ANSWER], ran = ran, max_tokens = 3900
    )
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


def _game(functions):
    parts = ["<!doctype html>", "<script>", "const birds = [];"]
    for n in range(functions):
        parts += [
            f"function step{n}(bird) {{",
            *[f"  bird.y += {n} * {k};" for k in range(12)],
            "}",
        ]
    return "\n".join(parts)


@pytest.mark.parametrize("opens", ["cat > test_ledger.py <<'EOF'", "code = r'''"])
@pytest.mark.parametrize("limit", [600, 4000])
def test_the_line_that_opens_a_value_is_always_in_its_outline(opens, limit):
    """Without it the model does not know that a heredoc or a quoted text is left to close."""
    checks = [f"check_{n} = run({n})  # one of many lines at the left edge" for n in range(300)]
    tests = [f"def test_{n}():\n    assert check_{n} == {n}\n" for n in range(60)]
    text = "\n".join([opens, *checks, *tests])

    first, _, rest = cut_calls._in_short(text, limit).partition("\n")

    assert first.startswith(f"{opens}  […") and first.endswith(" lines…]")
    assert text.endswith(rest[-limit // 2 :])


def test_a_long_value_keeps_an_outline_of_its_start():
    text = _game(30) + "\nfunction last(bird) {\n  bird.x"
    short = cut_calls._in_short(text, 4000)
    assert len(short) <= 4000 and text.endswith(short[-2500:])
    # Every function written so far is there once, in order.
    names = [line for line in short.split("\n") if line.startswith("function ")]
    whole = [line for line in text.split("\n") if line.startswith("function ")]
    assert [name.split("  […")[0] for name in names] == whole
    # What is left out below one is said, and nowhere in the part that is there word for word.
    folded = [name for name in names if name.endswith(" lines…]")]
    assert len(folded) > 15 and "lines…]" not in short[-2500:]
    lines = text.split("\n")
    below = lines.index(whole[1]) - lines.index(whole[0]) - 1
    assert names[0] == f"{whole[0]}  […{below} lines…]"


@pytest.mark.parametrize(
    "text",
    ["\n".join(f"line {n} of a letter" for n in range(900)), "word " * 4000],
    ids = ["lines", "one line"],
)
def test_a_text_without_blocks_keeps_its_first_line_and_its_end(text):
    short = cut_calls._in_short(text, 4000)
    first, _, end = short.rpartition(" lines…]\n")
    assert text.endswith(end) and 3500 < len(short) <= 4000
    assert bool(first) == ("\n" in text) and text.startswith(first.partition("  […")[0])


def test_the_saved_history_holds_the_call_once_and_whole(monkeypatch, tmp_path):
    from core.inference import compaction_transcript
    from core.rag import conversation_archive

    archived, written = [], []
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    monkeypatch.setattr(llama_cpp, "_search_recall", lambda *_a, **_k: None)
    answers = {"enabled": True, "can_archive": True, "reachable": True, "note_branch": None}
    for name, answer in answers.items():
        monkeypatch.setattr(conversation_archive, name, lambda *_a, answer = answer, **_k: answer)
    monkeypatch.setattr(
        conversation_archive, "archive_turns", lambda _id, gone, **_k: archived.extend(gone) or 1
    )
    monkeypatch.setattr(
        compaction_transcript, "write", lambda _id, branch, **_k: written.append(list(branch))
    )
    monkeypatch.setattr(tools, "execute_tool", lambda *_a, **_k: "a file\n" * 500)
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    looks = [f"ls {n}" for n in range(6)]
    listings = [_pieces("terminal", json.dumps({"command": look}), [], tokens = 20) for look in looks]
    for index, (reply,) in enumerate(listings):
        reply[0] = reply[0].replace("srv0", f"look{index}")
    page = _pieces("terminal", raw, [4000, 9000, 14000])
    _run(
        monkeypatch,
        tmp_path,
        [*sum(listings[:2], []), *page, *sum(listings[2:], []), _ANSWER],
        thread_id = "t",
    )

    def _commands(messages):
        calls = (call for message in messages for call in message.get("tool_calls") or ())
        return [json.loads(call["function"]["arguments"])["command"] for call in calls]

    wanted = [*looks[:2], json.loads(raw)["command"], *looks[2:]]
    # Not the shortened copy the model is shown, and no half-written reply as something it said.
    for messages in (written[-1], archived):
        assert _commands(messages) == wanted[: len(_commands(messages))]
        assert len(_commands(messages)) > 3
        assert not any("row 1" in str(m["content"]) for m in messages if m["role"] == "assistant")


def _module(part, functions = 9):
    """A module of functions, each a few lines long, worded a little differently each time."""
    return "import re\n\n" + "".join(
        f"def step_{n}(value: int) -> int:\n    # {part} pass\n    if value < {n}:\n"
        f"        raise ValueError('step {n}')\n    return value + {n}\n\n\n"
        for n in range(functions)
    )


# Few functions, each long enough for an outline of them all to be short.
_LONG = "".join(
    f"def step_{n}(value):\n"
    + "".join(f"    value = value + {n} * {k}  # one more line\n" for k in range(26))
    + "    return value\n\n\n"
    for n in range(14)
)
_TESTED = _module("first") + "def test_all():\n    assert step_1(1) == 2\n\n\ntest_all()\n"


@pytest.mark.parametrize("name, field", [("python", "code"), ("terminal", "command")])
def test_a_call_that_begins_again_runs_as_it_was_written_once(monkeypatch, tmp_path, name, field):
    raw = json.dumps({field: _TESTED + "\n" + _module("second")})
    tool = {"python": tools.PYTHON_TOOL, "terminal": tools.TERMINAL_TOOL}[name]
    ran = []
    payloads, events = _run(
        monkeypatch,
        tmp_path,
        [_reply(name, raw[:-40], "length"), _ANSWER],
        offered = (tool,),
        ran = ran,
    )
    assert ran == [{field: _TESTED}]
    call, result = payloads[1]["messages"][-2:]
    assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == ran[0]
    assert result["content"] == "ok" and events[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize("name", _FORMATS)
@pytest.mark.parametrize("order", ["path first", "path last"])
def test_a_file_that_begins_again_is_created_as_it_was_written_once(
    monkeypatch, tmp_path, name, order
):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_llama_post_json", _server(_FORMATS[name]))
    edits = [{"old_string": "", "new_string": _TESTED + "\n" + _module("second")}]
    known = {"path": "a.py"} if order == "path first" else {}
    raw = json.dumps({**known, "edits": edits})[:-40]
    # Without its path the model is asked for that alone.
    path = [] if known else [_reply("edit_file", 'a.py"}', "tool_calls", "call_2")]
    ran = []
    payloads, events = _run(
        monkeypatch,
        tmp_path,
        [_reply("edit_file", raw, "length"), *path, _ANSWER],
        offered = (tools.EDIT_FILE_TOOL, tools.TERMINAL_TOOL),
        ran = ran,
    )
    assert ran == [{"path": "a.py", "edits": [{"old_string": "", "new_string": _TESTED}]}]
    if path:
        shown = _open_text(payloads[1])
        assert shown.endswith(("<parameter=path>\n", '"path": "', 'path:<|"|>'))
        assert "asked" not in json.dumps(payloads[2]["messages"][-2])
    assert events[-1]["finish_reason"] == "stop"


def test_a_file_that_begins_again_without_what_it_replaces_is_kept(monkeypatch, tmp_path):
    raw = json.dumps({"edits": [{"new_string": _TESTED + "\n" + _module("second")}]})
    ran = []
    payloads, _ = _run(
        monkeypatch,
        tmp_path,
        [_reply("edit_file", raw[:-40], "length"), _ANSWER],
        offered = (tools.EDIT_FILE_TOOL, tools.TERMINAL_TOOL),
        ran = ran,
    )
    noted = payloads[1]["messages"][-1]["content"]
    assert not ran and "begun again from the top" in noted
    assert _saved(tmp_path, noted) == _TESTED.rstrip()


def test_a_text_that_is_no_program_when_it_begins_again_is_kept(monkeypatch, tmp_path):
    once = "content = '''" + _module("first")
    raw = json.dumps({"code": once + "\n" + _module("second")})
    ran = []
    payloads, events = _run(
        monkeypatch,
        tmp_path,
        [_reply("python", raw[:-40], "length"), _ANSWER],
        offered = (tools.PYTHON_TOOL,),
        ran = ran,
    )
    noted = payloads[1]["messages"][-1]
    assert not ran and "begun again from the top" in noted["content"]
    assert _saved(tmp_path, noted["content"]).startswith(once.rstrip())
    assert events[-1]["finish_reason"] == "stop"


def test_a_call_that_goes_round_in_a_circle_keeps_one_round(monkeypatch, tmp_path):
    ahead = "<script>\n    const canvas = document.getElementById('game');\n"
    circle = "".join(
        f"    function handle{name}(event) {{\n        event.preventDefault();\n"
        f"        jump('{name}', event.touches[0].clientX, event.touches[0].clientY);\n    }}\n\n"
        for name in ("TouchStart", "TouchMove", "TouchEnd", "Wheel", "KeyUp")
    )
    parts = [ahead + circle, circle * 2, circle * 2, circle[:300]]
    raw = json.dumps({"code": "".join(parts)})[:-2]
    assert not any(
        cut_calls.before_it_repeated(json.dumps({"code": "".join(parts[:n])})[:-2]) for n in (1, 2)
    )
    payloads, events = _run(
        monkeypatch,
        tmp_path,
        [_reply("python", raw, "length"), _ANSWER],
        offered = (tools.PYTHON_TOOL,),
        ran = [],
    )
    noted = payloads[1]["messages"][-1]
    assert noted["role"] == "tool" and "the same part over and over" in noted["content"]
    assert _saved(tmp_path, noted["content"]) == (ahead + circle).rstrip()
    assert "still missing" in noted["content"]
    assert events[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "text",
    [
        _module("first", 30),
        # The same few openings again and again, as pages and scripts have them.
        '<div class="row">\n  <p>text</p>\n</div>\n<section class="card">\n  <p>text</p>\n</section>\n'
        * 30,
        "".join(
            f"with open('{n}') as f:\n    f.read()\nfor row in rows:\n    pass\n" for n in range(40)
        ),
        "a sentence of a long text\n" * 90,
        "",
    ],
)
def test_a_call_that_only_goes_on_is_left_alone(text):
    assert cut_calls.before_it_repeated(json.dumps({"code": text})[:-2]) is None


def test_an_edit_that_repeats_the_lines_it_replaces_is_left_alone():
    edits = [{"old_string": _module("first"), "new_string": _module("second")}]
    raw = json.dumps({"path": "a.py", "edits": edits})
    assert cut_calls.before_it_repeated(raw[:-20]) is None


def _opened(
    arguments,
    end,
    write,
    limit = 3000,
):
    """The end of the arguments a call goes on from, and what the model is shown of it."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    raw = raw[: len(raw) - end]
    render = _server(write)
    call = {"id": "c", "function": {"name": "edit_file", "arguments": raw}}

    def _prompt(message):
        body = {"messages": [{"role": "user", "content": "x"}], "add_generation_prompt": False}
        if message:
            result = {"role": "tool", "tool_call_id": "c", "name": "edit_file", "content": "ok"}
            body["messages"] += [message, result]
        return render(None, "/apply-template", body)["prompt"]

    opened = cut_calls.open_call([call], "", render = _prompt, limit = limit)
    if opened is None:
        return None
    shown, [kept] = opened
    assert raw.startswith(kept["function"]["arguments"]) and len(shown) <= limit
    return kept["function"]["arguments"], shown


@pytest.mark.parametrize("name", _FORMATS)
def test_a_line_break_that_was_written_is_not_asked_for_again(name):
    text = '    """Whole numbers only."""\n    '
    raw = json.dumps({"path": "a.py", "edits": [{"old_string": "", "new_string": text}]})
    kept, shown = _opened(raw, 4, _FORMATS[name])
    if name == "gemma":
        # Written as it is, a break at the end of a message is cut off by templates and servers.
        assert kept.endswith('only.\\"\\"\\"') and shown.endswith('only."""')
    else:
        # The model reads `"""\\n` as other words than `"""`: left there, it goes on in that line.
        assert kept.endswith('\\"\\"\\"\\n') and shown.endswith('\\"\\"\\"\\n')


@pytest.mark.parametrize("name", _FORMATS)
def test_a_long_value_that_is_finished_does_not_end_the_call(name):
    edits = [{"new_string": _module("first", 60), "old_string": "def step_1(value: int)"}]
    raw = json.dumps({"edits": edits, "path": "a.py"})
    kept, shown = _opened(raw, len(raw) - raw.index('(value: int)"}'), _FORMATS[name])
    assert kept == raw[: raw.index('(value: int)"}')]
    assert shown.endswith("def step_1") and "return value + 59" in shown


@pytest.mark.parametrize(
    "cut, end",
    [
        ('"}], "path": "a.py"}', '"}], "path": "a.py'),
        ('"}], "path": "a.py"', '"}], "path": "a.py'),
        ('"}], "path": "', ""),
        ('"}], "pa', ""),
        ('"', ""),
    ],
)
def test_a_call_cut_between_two_values_goes_on_from_the_last_one(cut, end):
    text = '{"edits": [{"old_string": "", "new_string": "x = \\"1\\"\\ny = 2'
    kept, shown = _opened(text + cut, 0, _tagged)
    assert kept == text + end and shown.endswith("a.py" if end else "y = 2")


@pytest.mark.parametrize("finish", ["length", "tool_calls"])
def test_an_outline_the_model_copies_gets_into_no_file(monkeypatch, tmp_path, finish):
    code = _module("first", 60)
    raw = json.dumps({"path": "a.py", "edits": [{"old_string": "", "new_string": code}]})
    cut = raw.index("def step_40")
    copied = "def step_0(value: int) -> int:  […6 lines…]\n" * (finish == "length") + (
        "def step_41(value: int) -> int:  […6 lines…]\ndef step_42(value: int) -> int:  […6 lines…]\n"
    )
    rest = json.dumps(code[code.index("def step_40") : code.index("def step_41")] + copied)[1:-1]
    begun = raw[raw.index("def step_40") : raw.index("def step_41")]
    first = _pieces("edit_file", raw, [cut])[0]
    last = _pieces("edit_file", raw, [cut + len(begun)], kept = cut_calls._up_to_its_break)[1]
    head = {"index": 0, "id": "srv1", "type": "function"}
    second = [
        _sse({"tool_calls": [{**head, "function": {"name": "edit_file", "arguments": ""}}]}),
        _sse({"tool_calls": [{"index": 0, "function": {"arguments": rest}}]}),
        _sse(
            {"tool_calls": [{"index": 0, "function": {"arguments": '"}]}' * (finish != "length")}}]}
        ),
        _finish(finish),
        _usage(900),
        _done(),
    ]
    ran = []
    payloads, _ = _run(
        monkeypatch,
        tmp_path,
        [first, second, last, _ANSWER],
        offered = (tools.EDIT_FILE_TOOL, tools.TERMINAL_TOOL),
        ran = ran,
    )
    # The lines that stand for others are gone, and the model goes on from before them.
    assert ran == [json.loads(raw)]
    shown = _open_text(payloads[2])
    assert shown.endswith("return value + 40\\n\\n\\n") and "lines…]" not in shown


def test_a_reply_that_only_copies_the_outline_is_asked_once_more_without_it(monkeypatch, tmp_path):
    raw = json.dumps({"command": "cat > a.py <<'EOF'\n" + _LONG})
    cut = raw.index("def step_10")
    first = _pieces("terminal", raw, [cut], tokens = 6000)[0]
    head = {"index": 0, "id": "srv1", "type": "function"}
    copy = "\\n\\n\\ndef step_0(value):  [\\u202628 lines\\u2026]\\n" + '"}'
    second = [
        _sse({"tool_calls": [{**head, "function": {"name": "terminal", "arguments": copy}}]}),
        _finish("tool_calls"),
        _usage(20),
        _done(),
    ]
    for again in (False, True):
        ran = []
        last = second if again else _pieces("terminal", raw, [cut])[1]
        payloads, _ = _run(
            monkeypatch, tmp_path, [first, second, last, _ANSWER], ran = ran, window = 8192
        )
        shown = [_open_text(payload) for payload in payloads[1:3]]
        assert ["lines…]" in text for text in shown] == [True, False]
        if not again:
            assert ran == [json.loads(raw)]
            continue
        noted = payloads[3]["messages"][-1]["content"]
        assert not ran and noted.startswith("This call did not run")
        assert _saved(tmp_path, noted).rstrip() == json.loads(raw[:cut] + '"}')["command"].rstrip()


@pytest.mark.parametrize("ends", ["def step_1(value):\\n    return", '"}]}'])
def test_functions_without_a_body_are_not_taken_for_code(ends):
    raw = json.dumps({"edits": [{"old_string": "", "new_string": _module("first", 5)}]})[:-4]
    whole = "def step_5(value):\\n    return value\\n\\n\\n"
    heads = "def step_6(value):\\ndef step_7(value: int) -> int:\\n"
    assert cut_calls.before_the_outline(raw + whole + heads + ends, len(raw)) == raw + whole
    assert cut_calls.before_the_outline(raw + whole + ends, len(raw)) == raw + whole + ends
    # What stood in the call before it was cut is the model's own.
    text = raw + whole + heads
    assert cut_calls.before_the_outline(text + ends, len(text)) == text + ends


def _call_at(index, call_id, arguments):
    function = {"name": "terminal", "arguments": arguments}
    call = {"index": index, "id": call_id, "type": "function", "function": function}
    return _sse({"tool_calls": [call]})


def test_a_copied_outline_does_not_run_when_another_call_follows(monkeypatch, tmp_path):
    raw = json.dumps({"command": "cat > a.py <<'EOF'\n" + _module("first", 60)})
    cut = raw.index("def step_40")
    later = '{"command":"' + "echo later;" * 30 + '"}'
    copied = '\\n\\n\\ndef step_41(value: int) -> int:  […6 lines…]\\nEOF"}'
    # The word that ends before the line breaks is written again after the copy is dropped.
    first, last = _pieces("terminal", raw, [cut], kept = cut_calls._up_to_its_break)
    second = [_call_at(0, "n0", copied), _call_at(1, "n1", later)]
    second += [_finish("tool_calls"), _usage(900), _done()]
    ran = []
    payloads, events = _run(monkeypatch, tmp_path, [first, second, last, _ANSWER], ran = ran)
    assert len(payloads) == 4 and "lines…]" not in str(ran)
    assert [command["command"].partition("\n")[0] for command in ran] == ["cat > a.py <<'EOF'"]
    ended = [event["tool_call_id"] for event in events if event["type"] == "tool_end"]
    assert sorted(ended) == ["n1", "srv0"]


def test_a_call_begun_after_the_resumed_one_runs_with_it(monkeypatch, tmp_path):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    first, second = _pieces("terminal", raw, [4000])
    second.insert(-3, _call_at(1, "n1", '{"command":"ls"}'))
    ran = []
    _run(monkeypatch, tmp_path, [first, second, _ANSWER], ran = ran)
    assert ran == [json.loads(raw), {"command": "ls"}]


def test_a_command_that_writes_two_files_alike_goes_on(monkeypatch, tmp_path):
    style = "".join(
        f".{name} {{\n    color: red;\n}}\n" for name in ("container", "header", "footer", "button")
    )
    files = [
        f"cat > {name}.html <<'EOF'\n<style>\n{style}</style>\n<p>{name}</p>\nEOF\n"
        for name in ("index", "about")
    ]
    command = "".join(files)
    raw = json.dumps({"command": command})
    ran = []
    streams = [*_pieces("terminal", raw, [raw.index("about</p>")]), _ANSWER]
    _run(monkeypatch, tmp_path, streams, ran = ran)
    assert ran == [{"command": command}]
    # All of it once more is still a new start.
    again = cut_calls.before_it_repeated(json.dumps({"command": command * 2})[:-20])
    assert again.text == command.rstrip()


def test_a_recall_does_not_stand_behind_the_open_call(monkeypatch, tmp_path):
    from core.inference import compaction_transcript
    from core.rag import conversation_archive

    def _recall(conversation, _thread, *, style, **_):
        found = {"prefix": "RECALLED ", "events": [], "sources": 1}
        found["messages"] = [{"role": "assistant", "content": "RECALLED"}]
        return llama_cpp._inject_recall(conversation, found, style), found, 10, False

    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    monkeypatch.setattr(llama_cpp, "_search_recall", _recall)
    answers = {"enabled": True, "can_archive": True, "reachable": True, "note_branch": None}
    for name, answer in {**answers, "archive_turns": 1}.items():
        monkeypatch.setattr(conversation_archive, name, lambda *_a, answer = answer, **_k: answer)
    monkeypatch.setattr(compaction_transcript, "write", lambda *_a, **_k: None)
    turn = [
        {"role": "user", "content": "And this? " + "word " * 150},
        {"role": "assistant", "content": "answer " * 100},
    ]
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    ran = []
    payloads, _ = _run(
        monkeypatch,
        tmp_path,
        [*_pieces("terminal", raw, [2500, 5000, 9000]), _ANSWER],
        messages = [*turn * 12, dict(_QUESTION)],
        offered = (tools.TERMINAL_TOOL, tools.SEARCH_CONVERSATION_TOOL),
        thread_id = "t",
        window = 8192,
        ran = ran,
    )
    assert "RECALLED" in str(payloads[1]["messages"])
    assert all("<tool_call>" in _open_text(payload) for payload in payloads[1:4])
    assert ran == [json.loads(raw)]


@pytest.mark.parametrize("brings, requests", [("", 1), ("x", 130)])
def test_a_call_that_hardly_grows_ends_the_run(monkeypatch, tmp_path, brings, requests):
    raw = json.dumps({"command": "cat > page.html <<'EOF'\n" + _PAGE})
    first = _pieces("terminal", raw, [4000])[0]
    more = [_call_at(0, "new", brings), _finish("length"), _usage(1), _done()]
    ran = []
    streams = [first, *(list(more) for _ in range(requests)), _ANSWER]
    payloads, _ = _run(monkeypatch, tmp_path, streams, ran = ran)
    noted = [p for p in payloads if "This call did not run" in str(p["messages"][-1]["content"])]
    # However long it went on, its text is kept.
    assert noted and not ran and "row 1 " in _saved(tmp_path, noted[0]["messages"][-1]["content"])


def test_a_second_part_with_the_same_loops_is_no_new_start(monkeypatch, tmp_path):
    code = "".join(
        f"for row in rows:\n    {part}(row)\nif errors:\n    print('{part}', errors)\n"
        f"while warnings:\n    print('{part}', warnings.pop())\n"
        for part in ("load", "check")
    )
    raw = json.dumps({"code": code + "print('all done')\n"})
    ran = []
    streams = [*_pieces("python", raw, [raw.index("all done")]), _ANSWER]
    _run(monkeypatch, tmp_path, streams, offered = (tools.PYTHON_TOOL,), ran = ran)
    assert ran == [json.loads(raw)]
