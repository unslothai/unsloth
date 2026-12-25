# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool call the window cut off goes on where it stopped, in the model's own words. Where the server
cannot go on with it, it does not run, and its text is kept in a file."""

import json
import re
import sys
import time
from pathlib import Path

import pytest

from core.inference import compaction_transcript, cut_calls, llama_cpp, tools, turn_record
from core.rag import conversation_archive

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut_thoughts import _ANSWER, _QUESTION, _count, ask
from test_length_truncated_reasoning_continuation import _done, _finish, _sse, _usage

_PAGE = "".join(f'<p class="n{n}">row {n} \u2600 \\ done</p>\n' for n in range(600))
_COMMAND = "cat > page.html <<'EOF'\n" + _PAGE
_RAW = json.dumps({"command": _COMMAND})
_NOT_RUN = "This call did not run"


def _json(call):
    return json.dumps(json.loads(call["function"]["arguments"]), ensure_ascii = False)


def _tagged(call):
    parts = "".join(
        f"<parameter={key}>\n"
        + (value if isinstance(value, str) else json.dumps(value, ensure_ascii = False))
        + "\n</parameter>\n"
        for key, value in json.loads(call["function"]["arguments"]).items()
    )
    return (
        f"\n\n<tool_call>\n<function={call['function']['name']}>\n{parts}</function>\n</tool_call>"
    )


def _gemma(call):
    def _value(value):
        if isinstance(value, str):
            return f'<|"|>{value.strip()}<|"|>'
        if isinstance(value, list):
            return "[" + ",".join(map(_value, value)) + "]"
        return "{" + ",".join(f"{key}:{_value(item)}" for key, item in value.items()) + "}"

    arguments = _value(json.loads(call["function"]["arguments"]))
    return f"<|tool_call>call:{call['function']['name']}{arguments}<tool_call|>"


def _own_message(call):
    return f"<|end|><|assistant|> to=functions.{call['function']['name']}<|message|>{_json(call)}"


_FORMATS = {
    "tagged": _tagged,
    "json": lambda call: (
        f'\n<tool_call>\n{{"name": "{call["function"]["name"]}", "arguments": {_json(call)}}}\n</tool_call>'
    ),
    "gemma": _gemma,
    "own message": _own_message,
    "bare json": lambda call: (
        f'{{"name": "{call["function"]["name"]}", "parameters": {_json(call)}}}'
    ),
}


def _server(name, refuses = False):
    """The template of one model, as llama-server's /apply-template renders it."""

    def _post(_self, path, body):
        if path != "/apply-template" or (refuses and body.get("continue_final_message")):
            return None
        _question, *reply = body["messages"]
        asked = "<|user|>x<|end|><|assistant|>"
        if not reply:
            return {"prompt": asked}
        last, *results = reply
        calls = last.get("tool_calls") or []
        assert body["add_generation_prompt"] is False
        # The server answers 400 to a prompt that would end in an assistant message with calls.
        assert [result["tool_call_id"] for result in results] == [call["id"] for call in calls]
        assert not calls or not body.get("continue_final_message")
        if name == "own message" and body.get("continue_final_message"):
            asked += f"<|thought|>{last.get('reasoning_content', '')}"
        text, written = last["content"], "".join(map(_FORMATS[name], calls))
        written += "<|end|><|tool|>ok<|end|>" * len(results)
        if name == "gemma":
            return {"prompt": asked + written + text}
        return {"prompt": asked + ("" if name == "bare json" and calls else text) + written}

    return _post


def _speak(monkeypatch, name, **kwargs):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_llama_post_json", _server(name, **kwargs))


@pytest.fixture
def go(monkeypatch, ask):
    """Runs the tool loop with scripted replies: its payloads, its events, and the calls that ran."""
    _speak(monkeypatch, "tagged")

    def run(
        streams,
        window = 4096,
        **kwargs,
    ):
        ran = []
        monkeypatch.setattr(
            tools, "execute_tool", lambda _name, call, **_: ran.append(call) or "ok"
        )
        kwargs.setdefault("tools", [tools.TERMINAL_TOOL, tools.PYTHON_TOOL, tools.EDIT_FILE_TOOL])
        payloads, events, _ = ask("loop", streams, window, **kwargs)
        return payloads, events, ran

    return run


def _piece(
    arguments,
    name = "",
    call_id = None,
    index = 0,
):
    call = {"index": index, "function": {"name": name, "arguments": arguments}}
    return _sse({"tool_calls": [{**call, "id": call_id, "type": "function"} if call_id else call]})


def _reply(
    name,
    arguments,
    stop,
    call_id = "call_1",
    tokens = 1948,
):
    return [_piece(arguments, name, call_id), _finish(stop), _usage(tokens), _done()]


def _pieces(
    name,
    arguments,
    cuts,
    tokens = 1800,
    before = (),
    kept = cut_calls._at_rest,
):
    """The replies that write one call, cut at these places, as the server streams them."""
    streams, start = [], 0
    for end in [*cuts, len(arguments)]:
        # A request that goes on with a call names it once more, under an id of its own.
        lines = [*map(_sse, before if not start else ()), _piece("", name, f"srv{start}")]
        lines += [_piece(arguments[at : min(at + 97, end)]) for at in range(start, end, 97)]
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


def _saved(tmp_path, content):
    return (tmp_path / re.search(r"is saved to (\S+\.txt)", content)[1]).read_text(encoding = "utf-8")


def _module(part, functions = 9):
    """A module of functions, each a few lines long, worded a little differently each time."""
    return "import re\n\n" + "".join(
        f"def step_{n}(value: int) -> int:\n    # {part} pass\n    if value < {n}:\n"
        f"        raise ValueError('step {n}')\n    return value + {n}\n\n\n"
        for n in range(functions)
    )


# As long as a text has to be before it can count as begun again.
_LONG = _module("first", 25)
_TESTED = _LONG + "def test_all():\n    assert step_1(1) == 2\n\n\ntest_all()\n"
_TWICE = _TESTED + "\n" + _module("second")
_BEFORE_AND_AFTER = "\n".join(
    f"## {when}\n\n```python\n"
    + "".join(f"def {name}(x):\n    return {how}\n\n" for name in ("load", "store", "parse"))
    + "```\n"
    for when, how in (("Before", "x + 1"), ("After", "1 + x"))
)
_RULES = "".join(
    f".{n} {{\n  color: red;\n}}\n" for n in ("header", "footer", "sidebar", "content")
)


# The call goes on where it stopped


@pytest.mark.parametrize("name", _FORMATS)
@pytest.mark.parametrize("thread", [None, "t"], ids = ["temporary", "saved"])
def test_the_call_goes_on_where_it_stopped(monkeypatch, go, name, thread):
    _speak(monkeypatch, name)
    edit = {"path": "page.html", "edits": [{"old_string": "", "new_string": _PAGE}]}
    raw, cuts = json.dumps(edit, ensure_ascii = False), [5000, 9001, 13002, 17003]
    payloads, events, ran = go([*_pieces("edit_file", raw, cuts), _ANSWER], thread_id = thread)
    # Written once, whole, and the model was told nothing at all.
    assert ran == [edit] and events[-1]["finish_reason"] == "stop"
    opening = _FORMATS[name]({"function": {"name": "edit_file", "arguments": "{}"}}).lstrip()
    for payload, cut in zip(payloads[1:], cuts):
        shown = _open_text(payload)
        assert payload["messages"][:-1] == payloads[0]["messages"]
        assert shown.startswith(opening[:20]) and "page.html" in shown
        # A call that is its own message follows the thought, not an answer.
        assert bool(payload["messages"][-1]["content"]) is (name != "own message")
        # It ends exactly where the arguments kept so far end.
        kept = json.loads(cut_calls._up_to_its_break(raw[:cut]) + '"}]}')["edits"][0]["new_string"]
        end = json.dumps(kept[-60:], ensure_ascii = False)[1:-1]
        assert shown.endswith(kept.rstrip()[-60:] if name == "gemma" else end)
        assert _count(payload["messages"], None, payload["tools"]) < 4096 * 3 // 4


def test_the_chat_shows_one_card_that_keeps_filling(go):
    _, events, _ = go([*_pieces("terminal", _RAW, [4000, 9000]), _ANSWER])
    cards = [event for event in events if event["type"] in ("tool_start", "tool_end")]
    assert {event["tool_call_id"] for event in cards} == {"srv0"}
    assert [event["type"] for event in cards].count("tool_end") == 1 and cards[-1]["result"] == "ok"
    assert "".join(event["text"] for event in events if event["type"] == "tool_args") == _RAW
    starts = [event["arguments"] for event in cards if event["type"] == "tool_start"]
    assert starts == [{}, json.loads(_RAW)]


@pytest.mark.parametrize("name", ["tagged", "own message"])
def test_what_stood_before_the_call_stays_with_it(monkeypatch, go, name):
    _speak(monkeypatch, name)
    thought, text = "The page needs six hundred rows.", "Writing it now." * (name == "tagged")
    before = [{"reasoning_content": thought}, *([{"content": text}] if text else [])]
    streams = [*_pieces("terminal", _RAW, [4000, 9000], before = before), _ANSWER]
    payloads, _, _ = go(streams, window = 32768)
    opens = {
        "tagged": f"{text}\n\n<tool_call>",
        "own message": f"{thought}\n<|end|><|assistant|> to=",
    }
    for payload in payloads[1:3]:
        assert _open_text(payload).startswith(opens[name])
        assert payload["messages"][-1]["reasoning_content"].startswith(thought)
    question, turn, result = payloads[3]["messages"][-3:]
    assert "continue_final_message" not in payloads[3]
    assert (question["role"], turn["role"], result["role"]) == ("user", "assistant", "tool")
    assert (turn["content"] or "") == text and turn["reasoning_content"] == thought
    assert [json.loads(_json(call)) for call in turn["tool_calls"]] == [json.loads(_RAW)]


def test_a_call_in_a_reply_the_user_continues_goes_on_behind_its_text(go):
    begun = {"role": "assistant", "content": "The page needs rows."}
    streams = [*_pieces("terminal", _RAW, [4000]), _ANSWER]
    payloads, _, ran = go(streams, messages = [_QUESTION, begun], continue_final_message = True)
    assert _open_text(payloads[1]).startswith("The page needs rows.\n\n<tool_call>")
    assert [message["role"] for message in payloads[1]["messages"]] == ["user", "assistant"]
    assert ran == [json.loads(_RAW)]


def test_the_calls_around_it_run_once_with_it(go):
    first, second = (
        [line.replace('"index": 0', '"index": 1') for line in lines]
        for lines in _pieces("terminal", _RAW, [4000])
    )
    second.insert(-3, _piece('{"command":"pwd"}', "terminal", "n1", 2))
    streams = [[_piece('{"command":"ls"}', "terminal", "ls"), *first]]
    streams += [[_piece("", "terminal", "other"), *second], _ANSWER]
    payloads, _, ran = go(streams)
    assert _open_text(payloads[1]).count("<tool_call>") == 2
    assert ran == [{"command": "ls"}, json.loads(_RAW), {"command": "pwd"}]


def test_a_limit_above_the_window_is_kept_over_all_parts_of_a_call(go):
    payloads, events, ran = go(_pieces("terminal", _RAW, [9000, 15000], 2500), max_tokens = 5000)
    assert [payload["max_tokens"] for payload in payloads] == [5000, 2500] and not ran
    assert events[-1]["finish_reason"] == "length"


def test_a_recall_does_not_stand_behind_the_open_call(monkeypatch, go):
    def _recall(conversation, _thread, *, style, **_):
        found = {"prefix": "RECALLED ", "events": [], "sources": 1}
        found["messages"] = [{"role": "assistant", "content": "RECALLED"}]
        return llama_cpp._inject_recall(conversation, found, style), found, 10, False

    monkeypatch.setattr(llama_cpp, "_search_recall", _recall)
    _archive(monkeypatch, lambda *_a, **_k: 1, lambda *_a, **_k: None)
    turn = [
        {"role": "user", "content": "And this? " + "word " * 150},
        {"role": "assistant", "content": "answer " * 100},
    ]
    payloads, _, ran = go(
        [*_pieces("terminal", _RAW, [2500, 5000, 9000]), _ANSWER],
        window = 8192,
        messages = [*turn * 12, dict(_QUESTION)],
        tools = [tools.TERMINAL_TOOL, tools.SEARCH_CONVERSATION_TOOL],
        thread_id = "t",
    )
    assert "RECALLED" in str(payloads[1]["messages"]) and ran == [json.loads(_RAW)]
    assert all("<tool_call>" in _open_text(payload) for payload in payloads[1:4])


def _archive(monkeypatch, archive_turns, write):
    answers = {"enabled": True, "can_archive": True, "reachable": True, "note_branch": None}
    for name, answer in answers.items():
        monkeypatch.setattr(conversation_archive, name, lambda *_a, answer = answer, **_k: answer)
    monkeypatch.setattr(conversation_archive, "archive_turns", archive_turns)
    monkeypatch.setattr(compaction_transcript, "write", write)


def test_the_saved_history_holds_the_call_once_and_whole(monkeypatch, ask):
    archived, written = [], []
    _speak(monkeypatch, "tagged")
    monkeypatch.setattr(llama_cpp, "_search_recall", lambda *_a, **_k: None)
    monkeypatch.setattr(tools, "execute_tool", lambda *_a, **_k: "a file\n" * 500)
    _archive(
        monkeypatch,
        lambda _id, gone, **_k: archived.extend(gone) or 1,
        lambda _id, branch, **_k: written.append(list(branch)),
    )
    looks = [
        _reply("terminal", json.dumps({"command": f"ls {n}"}), "tool_calls", f"look{n}", 20)
        for n in range(6)
    ]
    page = _pieces("terminal", _RAW, [4000, 9000, 14000])
    ask("loop", [*looks[:2], *page, *looks[2:], _ANSWER], thread_id = "t")
    wanted = ["ls 0", "ls 1", _COMMAND, *(f"ls {n}" for n in range(2, 6))]
    # Not the shortened copy the model is shown, and no half-written reply as something it said.
    for messages in (written[-1], archived):
        calls = [call for message in messages for call in message.get("tool_calls") or ()]
        commands = [json.loads(_json(call))["command"] for call in calls]
        assert commands == wanted[: len(commands)] and len(commands) > 3
        assert not any("row 1" in str(m["content"]) for m in messages if m["role"] == "assistant")


def test_a_call_cut_at_a_line_or_a_character_pair_ends_at_the_last_thing_written():
    for text, kept in (
        ("x\\n  \\n", "x"),
        ("x\\\\n", "x\\\\n"),
        ("x\\\\\\n", "x\\\\"),
        ("x\\ud83d", "x"),
        ("x\\ud83d\\ud", "x"),
        ("x\\ud83d\\ude00", "x\\ud83d\\ude00"),
        ("x\\u26", "x"),
        ("x\\", "x"),
    ):
        assert cut_calls._at_rest(f'{{"a": "{text}') == f'{{"a": "{kept}'


@pytest.mark.parametrize("sign", ["\\n", " ", "\\n  "])
def test_a_call_that_ends_in_thousands_of_breaks_is_read_at_once(sign):
    raw = '{"command": "echo one' + " and more words" * 2000 + sign * 8000
    started = time.process_time()
    assert cut_calls._inside_a_value(raw) == raw
    assert time.process_time() - started < 5


def _opened(arguments, name = "tagged"):
    """The end of the arguments a call goes on from, and what the model is shown of it."""
    call = {"id": "c", "function": {"name": "edit_file", "arguments": arguments}}

    def _prompt(message):
        result = {"role": "tool", "tool_call_id": "c", "name": "edit_file", "content": "ok"}
        messages = [{"role": "user", "content": "x"}, *([message, result] if message else ())]
        body = {"messages": messages, "add_generation_prompt": False}
        return _server(name)(None, "/apply-template", body)["prompt"]

    shown, [kept] = cut_calls.open_call([call], "", render = _prompt, limit = 3000, outlined = True)
    assert arguments.startswith(kept["function"]["arguments"]) and len(shown) <= 3000
    return kept["function"]["arguments"], shown


@pytest.mark.parametrize("name", _FORMATS)
def test_a_line_break_that_was_written_is_not_asked_for_again(name):
    kept, shown = _opened('{"path": "a.py", "edits": [{"new_string": "only.\\"\\"\\"\\n    ', name)
    if name == "gemma":
        # Written as it is, a break at the end of a message is cut off by templates and servers.
        assert kept.endswith('only.\\"\\"\\"') and shown.endswith('only."""')
    else:
        # The model reads `"""\\n` as other words than `"""`: left there, it goes on in that line.
        assert kept.endswith('\\"\\"\\"\\n') and shown.endswith('\\"\\"\\"\\n')


@pytest.mark.parametrize("name", _FORMATS)
def test_a_long_value_that_is_finished_does_not_end_the_call(name):
    raw = json.dumps({"edits": [{"new_string": _module("first", 60), "old_string": "def step_1"}]})
    kept, shown = _opened(raw[:-4], name)
    assert kept == raw[:-4] and shown.endswith("def step_1") and "return value + 59" in shown
    # Signs the format spells with two characters: what is shown still fits.
    _, shown = _opened('{"edits": [{"new_string": "' + 'a \\"b\\"\\n' * 2000, name)
    assert len(shown) > 2000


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
    kept, shown = _opened(text + cut)
    assert kept == text + end and shown.endswith("a.py" if end else "y = 2")


# What the model sees of a long call


@pytest.mark.parametrize("opens", ["cat > test_ledger.py <<'EOF'", "code = r'''"])
@pytest.mark.parametrize("limit", [600, 4000])
def test_the_line_that_opens_a_value_is_always_in_its_outline(opens, limit):
    """Without it the model does not know that a heredoc or a quoted text is left to close."""
    checks = [f"check_{n} = run({n})  # one of many lines at the left edge" for n in range(300)]
    tests = [f"def test_{n}():\n    assert check_{n} == {n}\n" for n in range(60)]
    text = "\n".join([opens, *checks, *tests])
    first, _, rest = cut_calls._in_short(text, limit, True).partition("\n")
    assert first.startswith(f"{opens}  […") and first.endswith(" lines…]")
    assert text.endswith(rest[-limit // 2 :])


def test_a_long_value_keeps_an_outline_of_its_start():
    blocks = (
        [f"function step{n}(bird) {{", *(f"  bird.y += {n} * {k};" for k in range(12)), "}"]
        for n in range(30)
    )
    lines = ["<script>", *sum(blocks, []), "function last(bird) {", "  bird.x"]
    text = "\n".join(lines)
    short = cut_calls._in_short(text, 4000, True)
    assert len(short) <= 4000 and text.endswith(short[-2500:]) and "lines…]" not in short[-2500:]
    # Every function written so far is there once, in order, with what is left out below it.
    names = [line for line in short.split("\n") if line.startswith("function ")]
    assert [name.split("  […")[0] for name in names] == [x for x in lines if x[:9] == "function "]
    assert names[0] == f"{lines[1]}  […13 lines…]"
    assert sum(name.endswith(" lines…]") for name in names) > 15


@pytest.mark.parametrize(
    "text",
    ["\n".join(f"line {n} of a letter" for n in range(900)), "word " * 4000],
    ids = ["lines", "one line"],
)
def test_a_text_without_blocks_keeps_its_first_line_and_its_end(text):
    short = cut_calls._in_short(text, 4000, True)
    first, _, end = short.rpartition(" lines…]\n")
    assert text.endswith(end) and 3500 < len(short) <= 4000
    assert bool(first) == ("\n" in text) and text.startswith(first.partition("  […")[0])


@pytest.mark.parametrize("finish", ["length", "tool_calls"])
def test_an_outline_the_model_copies_gets_into_no_file(go, finish):
    code = _module("first", 60)
    raw = json.dumps({"path": "a.py", "edits": [{"old_string": "", "new_string": code}]})
    cut, end = raw.index("def step_40"), raw.index("def step_41")
    folded = "def step_{}(value: int) -> int:  […6 lines…]\\n"
    copied = "".join(folded.format(n) for n in ([0] * (finish == "length") + [41, 42]))
    first = _pieces("edit_file", raw, [cut])[0]
    last = _pieces("edit_file", raw, [end], kept = cut_calls._up_to_its_break)[1]
    rest = raw[cut:end] + copied + '"}]}' * (finish != "length")
    payloads, _, ran = go([first, _reply("edit_file", rest, finish, "srv1"), last, _ANSWER])
    # The lines that stand for others are gone, and the model goes on from before them.
    assert ran == [json.loads(raw)]
    shown = _open_text(payloads[2])
    assert shown.endswith("return value + 40\\n\\n\\n") and "lines…]" not in shown


@pytest.mark.parametrize("again", [False, True])
def test_a_reply_that_only_copies_the_outline_is_asked_once_more_without_it(tmp_path, go, again):
    # Few functions, each long enough for an outline of them all to be short.
    long = "".join(
        f"def step_{n}(value):\n"
        + "".join(f"    value = value + {n} * {k}  # one more line\n" for k in range(26))
        + "    return value\n\n\n"
        for n in range(14)
    )
    raw = json.dumps({"command": "cat > a.py <<'EOF'\n" + long})
    cut = raw.index("def step_10")
    copy = '\\n\\n\\ndef step_0(value):  [\\u202628 lines\\u2026]\\n"}'
    copies = _reply("terminal", copy, "tool_calls", "srv1", 20)
    first, last = _pieces("terminal", raw, [cut], tokens = 6000)
    payloads, _, ran = go([first, copies, copies if again else last, _ANSWER], window = 8192)
    assert ["lines…]" in _open_text(payload) for payload in payloads[1:3]] == [True, False]
    if not again:
        assert ran == [json.loads(raw)]
        return
    noted = payloads[3]["messages"][-1]["content"]
    assert not ran and noted.startswith(_NOT_RUN)
    assert _saved(tmp_path, noted).rstrip() == json.loads(raw[:cut] + '"}')["command"].rstrip()


def test_a_copied_outline_does_not_run_when_another_call_follows(go):
    raw = json.dumps({"command": "cat > a.py <<'EOF'\n" + _module("first", 60)})
    later = '{"command":"' + "echo later;" * 30 + '"}'
    copied = '\\n\\n\\ndef step_41(value: int) -> int:  […6 lines…]\\nEOF"}'
    # The word that ends before the line breaks is written again after the copy is dropped.
    cut = raw.index("def step_40")
    first, last = _pieces("terminal", raw, [cut], kept = cut_calls._up_to_its_break)
    second = [_piece(copied, "terminal", "n0"), _piece(later, "terminal", "n1", 1)]
    second += [_finish("tool_calls"), _usage(900), _done()]
    payloads, events, ran = go([first, second, last, _ANSWER])
    assert len(payloads) == 4 and "lines…]" not in str(ran)
    assert [call["command"].partition("\n")[0] for call in ran] == ["cat > a.py <<'EOF'"]
    ended = [event["tool_call_id"] for event in events if event["type"] == "tool_end"]
    assert sorted(ended) == ["n1", "srv0"]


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
    later = '{"code": "' + whole
    calls = [{"function": {"arguments": written}} for written in (raw, later + heads + ends)]
    assert cut_calls.without_the_copy(calls, len(raw))[0] == 1
    assert [call["function"]["arguments"] for call in calls] == [raw, later]


# A call that writes its text again


@pytest.mark.parametrize("name, field", [("python", "code"), ("terminal", "command")])
def test_a_call_that_begins_again_runs_as_it_was_written_once(go, name, field):
    raw = json.dumps({field: _TWICE})
    payloads, events, ran = go([_reply(name, raw[:-40], "length"), _ANSWER])
    assert ran == [{field: _TESTED}] and events[-1]["finish_reason"] == "stop"
    call, result = payloads[1]["messages"][-2:]
    assert json.loads(_json(call["tool_calls"][0])) == ran[0] and result["content"] == "ok"


@pytest.mark.parametrize("name", _FORMATS)
@pytest.mark.parametrize("order", ["path first", "path last"])
def test_a_file_that_begins_again_is_created_as_it_was_written_once(monkeypatch, go, name, order):
    _speak(monkeypatch, name)
    known = {"path": "a.py"} if order == "path first" else {}
    raw = json.dumps({**known, "edits": [{"old_string": "", "new_string": _TWICE}]})[:-40]
    # Without its path the model is asked for that alone.
    path = [] if known else [_reply("edit_file", 'a.py"}', "tool_calls", "call_2")]
    payloads, events, ran = go([_reply("edit_file", raw, "length"), *path, _ANSWER])
    assert ran == [{"path": "a.py", "edits": [{"old_string": "", "new_string": _TESTED}]}]
    if path:
        shown = _open_text(payloads[1])
        assert shown.endswith(("<parameter=path>\n", '"path": "', 'path:<|"|>'))
        assert "asked" not in json.dumps(payloads[2]["messages"][-2])
    assert events[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    "name, arguments, once",
    [
        ("edit_file", {"edits": [{"new_string": _TWICE}]}, _TESTED),
        ("python", {"code": "content = '''" + _TWICE}, "content = '''" + _TESTED),
    ],
    ids = ["more is missing", "no program"],
)
def test_a_text_that_begins_again_and_is_not_whole_is_kept(tmp_path, go, name, arguments, once):
    payloads, _, ran = go([_reply(name, json.dumps(arguments)[:-40], "length"), _ANSWER])
    noted = payloads[1]["messages"][-1]["content"]
    assert not ran and "begun again from the top" in noted
    assert _saved(tmp_path, noted).startswith(once.rstrip())


def test_a_call_that_goes_round_in_a_circle_keeps_one_round(tmp_path, go):
    ahead = "<script>\n    const canvas = document.getElementById('game');\n"
    circle = "".join(
        f"    function handle{name}(event) {{\n        event.preventDefault();\n"
        f"        jump('{name}', event.touches[0].clientX, event.touches[0].clientY);\n    }}\n\n"
        for name in ("TouchStart", "TouchMove", "TouchEnd", "Wheel", "KeyUp")
    )
    raws = [json.dumps({"code": ahead + circle * n + circle[:300]})[:-2] for n in (1, 2, 5)]
    assert [cut_calls.before_it_repeated(raw) for raw in raws[:2]] == [None, None]
    payloads, _, ran = go([_reply("python", raws[2], "length"), _ANSWER])
    noted = payloads[1]["messages"][-1]["content"]
    assert not ran and "the same part over and over" in noted and "still missing" in noted
    assert _saved(tmp_path, noted) == (ahead + circle).rstrip()


@pytest.mark.parametrize(
    "arguments",
    [
        {"code": _module("first", 30)},
        # The same few openings again and again, as pages and scripts have them.
        {
            "code": _LONG
            + '<div class="row">\n  <p>a</p>\n</div>\n<section class="b">\n  <p>c</p>\n</section>\n'
            * 30
        },
        {
            "code": _LONG
            + "".join(
                f"with open(a) as f:\n    f.read()\nfor row in f:\n    pass\nif rows:\n    pass\nshow({n})\n"
                for n in range(60)
            )
        },
        # Parts with the same headings and another text in each.
        {
            "code": _LONG
            + "".join(
                f"## Dish {n}\n\nIngredients:\n  - {n} eggs\n\nPreparation:\n  1. bake {n} minutes\n\n"
                f"Nutrition:\n  - {n}0 kcal\n\n"
                for n in range(1, 40)
            )
        },
        {"code": "a sentence of a long text\n" * 90},
        {"code": ""},
        {
            "path": "a",
            "edits": [{"old_string": _module("first", 30), "new_string": _module("second", 30)}],
        },
        # An example shown twice in a short text, one way and the other, and a few rules written twice.
        {"code": _BEFORE_AND_AFTER},
        {"code": _RULES * 2 + ".menu {"},
    ],
)
def test_a_call_that_only_goes_on_is_left_alone(arguments):
    assert cut_calls.before_it_repeated(json.dumps(arguments)[:-20]) is None


def test_a_command_that_writes_two_files_alike_goes_on(go):
    style = "".join(f".container-{n} {{\n    color: red;\n}}\n" for n in range(70))
    command = "".join(
        f"cat > {name}.html <<'EOF'\n<style>\n{style}</style>\n<p>{name}</p>\nEOF\n"
        for name in ("index", "about")
    )
    raw = json.dumps({"command": command})
    _, _, ran = go([*_pieces("terminal", raw, [raw.index("about</p>")]), _ANSWER])
    assert ran == [{"command": command}]
    # All of it once more is still a new start.
    again = cut_calls.before_it_repeated(json.dumps({"command": command * 2})[:-20])
    assert again.text == command.rstrip()


# Where it cannot go on


def test_a_call_the_server_cannot_go_on_with_leaves_its_text(monkeypatch, tmp_path, go):
    _speak(monkeypatch, "tagged", refuses = True)
    ls = _reply("terminal", '{"command":"ls"}', "tool_calls", "call_2")
    payloads, events, ran = go([_reply("terminal", _RAW[:3000], "length"), ls, _ANSWER])
    assert len(payloads) == 3 and ran == [{"command": "ls"}]
    question, call, result = payloads[1]["messages"][-3:]
    assert question["content"] == _QUESTION["content"]
    # An ordinary exchange: no message in the user's name, and arguments every template can render.
    shown = json.loads(_json(call["tool_calls"][0]))["command"]
    assert _COMMAND.startswith(shown) and len(shown) < 260
    assert result["role"] == "tool" and result["tool_call_id"] == call["tool_calls"][0]["id"]
    assert result["content"].startswith(_NOT_RUN)
    saved = _saved(tmp_path, result["content"])
    assert _COMMAND.startswith(saved) and len(saved) > 2200
    assert saved.rstrip("\n").splitlines()[-1] in result["content"]
    assert not (tmp_path / "page.html").exists() and events[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize("problem", ["key", "rejected", "turned down", "repeats", "hardly differs"])
def test_the_note_is_left_when_it_does_not_go_on(monkeypatch, go, problem):
    message = "The model produced output that does not match the expected peg format"
    error = f"data: {json.dumps({'error': {'code': 500, 'message': message, 'type': 'server_error'}})}\n"
    line = "echo the same line, which is a long one, as nobody would ever write it into a file, again and again\n"
    cut = {"key": '{"comm', "repeats": json.dumps({"command": line * 80})[:7000]}
    cut["hardly differs"] = json.dumps({"command": "".join(line + f"# {n}\n" for n in range(80))})[
        :7000
    ]
    streams = [_reply("terminal", cut.get(problem, _RAW[:5000]), "length")]
    streams += [[error]] if problem == "rejected" else []
    if problem == "turned down":
        opens = llama_cpp.LlamaCppBackend._open_stream

        def _open(self, url, payload, cancel_event):
            if payload.get("continue_final_message"):
                raise RuntimeError("llama-server returned 400: no such grammar")
            return opens(self, url, payload, cancel_event)

        monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_open_stream", _open)
    ls = _reply("terminal", '{"command":"ls"}', "tool_calls", "call_2")
    noted = len(streams)
    payloads, events, ran = go([*streams, ls, _ANSWER], max_tokens = 3900)
    assert ran == [{"command": "ls"}] and events[-1]["finish_reason"] == "stop"
    assert "continue_final_message" not in payloads[noted]
    assert payloads[noted]["messages"][-1]["content"].startswith(_NOT_RUN)
    assert [m["role"] for m in payloads[noted]["messages"]].count("user") == 1


@pytest.mark.parametrize(
    "delta",
    [
        {},
        {"content": "The page is fine."},
        {"reasoning_content": "The page is fine."},
        {
            "tool_calls": [
                {"index": 0, "id": "new", "function": {"name": "terminal", "arguments": ""}}
            ]
        },
    ],
    ids = ["nothing", "text", "thought", "no arguments"],
)
def test_a_call_still_half_written_never_runs(go, delta):
    second = [_sse(delta), _finish("stop"), _usage(9), _done()]
    payloads, _, ran = go([_pieces("terminal", _RAW, [4000])[0], second, _ANSWER])
    assert len(payloads) == 3 and ran == [] and "continue_final_message" not in payloads[2]
    assert payloads[2]["messages"][-1]["content"].startswith(_NOT_RUN)


@pytest.mark.parametrize("brings, requests", [("", 1), ("x", 130)])
def test_a_call_that_hardly_grows_ends_the_run(tmp_path, go, brings, requests):
    more = _reply("terminal", brings, "length", "new", 1)
    first = _pieces("terminal", _RAW, [4000])[0]
    payloads, _, ran = go([first, *(list(more) for _ in range(requests)), _ANSWER])
    last = [str(payload["messages"][-1]["content"]) for payload in payloads]
    noted = [text for text in last if _NOT_RUN in text]
    # However long it went on, its text is kept.
    assert noted and not ran and "row 1 " in _saved(tmp_path, noted[0])


def test_every_cut_is_continued_until_too_many_come_in_a_row(monkeypatch, go):
    _speak(monkeypatch, "tagged", refuses = True)
    most = llama_cpp._MAX_CUT_CALLS_IN_A_ROW
    cuts = [_reply("terminal", _RAW[: 2000 + 40 * n], "length", f"c{n}") for n in range(most + 1)]
    ls = _reply("terminal", '{"command":"ls"}', "tool_calls", "call_ok")
    payloads, events, ran = go([*cuts[:most], ls, *cuts])
    assert len(payloads) == 2 * most + 2 and len(ran) == 1
    assert events[-1]["finish_reason"] == "length"


def test_the_next_reply_gets_half_the_window(monkeypatch, go):
    _speak(monkeypatch, "tagged", refuses = True)
    messages = [{"role": "user", "content": "Read them."}]
    for n in range(4):
        function = {"name": "terminal", "arguments": json.dumps({"command": f"cat {n}"})}
        call = {"id": f"old_{n}", "type": "function", "function": function}
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"old_{n}", "content": f"{n} result " * 230},
        ]
    payloads, _, _ = go(
        [_reply("terminal", _RAW[:3000], "length"), _ANSWER],
        messages = [*messages, dict(_QUESTION)],
        tools = [tools.TERMINAL_TOOL],
    )
    before, after = (_count(p["messages"], tools = p["tools"]) for p in payloads)
    assert before > 2048 >= after
    assert int(re.search(r"about ([\d,]+) characters", str(payloads[1]))[1].replace(",", "")) > 0


def test_the_end_of_a_long_thought_stays_with_the_cut_call(monkeypatch, go):
    _speak(monkeypatch, "tagged", refuses = True)
    thought = " ".join(f"idea{n}" for n in range(1200))
    cut = [_sse({"reasoning_content": thought}), *_reply("terminal", _RAW[:900], "length")]
    payloads, _, _ = go([cut, _ANSWER])
    kept = payloads[1]["messages"][-2]["reasoning_content"]
    assert thought.endswith(kept) and kept.startswith("idea") and 900 < len(kept) <= 1024


@pytest.mark.parametrize("name", ["terminal", "web_search"], ids = ["short", "no tool reads it"])
def test_a_text_is_not_saved_for_nothing(monkeypatch, tmp_path, go, name):
    _speak(monkeypatch, "tagged", refuses = True)
    raw, tool = '{"command":"ls -la /data && echo \\u26', tools.TERMINAL_TOOL
    if name == "web_search":
        raw, tool = json.dumps({"query": "word " * 900})[:3000], tools.WEB_SEARCH_TOOL
    payloads, _, _ = go([_reply(name, raw, "length"), _ANSWER], tools = [tool])
    content = payloads[1]["messages"][-1]["content"]
    assert ("ls -la /data && echo " if name == "terminal" else "ends with:") in content
    assert "saved" not in content and not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["", "no_such_tool"])
def test_a_reply_cut_inside_the_name_is_not_continued_as_a_call(go, name):
    payloads, _, _ = go([_reply(name, "", "length"), _ANSWER])
    assert not any(m.get("tool_calls") for p in payloads[1:] for m in p["messages"])


def test_written_is_the_long_value_or_the_arguments_as_they_stand():
    for end in range(400, 700):
        text = cut_calls.written(_RAW[:end])
        assert _COMMAND.startswith(text) and len(text) > 300
        assert _COMMAND.startswith(cut_calls._opening(_RAW[:end])["command"])
    edit = json.dumps({"path": "a.py", "edits": [{"old_string": "", "new_string": _PAGE}]})
    assert _PAGE.startswith(cut_calls.written(edit[:2000]))
    # What replaces a longer text is kept with it.
    replaced = {"edits": [{"old_string": "old " * 300, "new_string": "new " * 200}]}
    for many in ({"rows": [f"value {n}" for n in range(200)]}, replaced):
        raw = json.dumps(many)[:-4]
        assert cut_calls.written(raw) == raw


def test_calls_before_the_cut_one_keep_their_arguments():
    make = json.dumps({"command": "make " * 200})
    calls = [
        {"id": name, "function": {"name": "terminal", "arguments": raw}}
        for name, raw in (("a", make), ("b", '{"command":"make te'))
    ]
    turn = cut_calls.cut_turn(calls, save = lambda _text: (None, True), room_chars = 0)
    assert json.loads(_json(turn.calls[0])) == json.loads(make)
    assert [result["tool_call_id"] for result in turn.results] == ["a", "b"]
    assert all(_NOT_RUN in result["content"] for result in turn.results)
    assert "make te" in turn.results[1]["content"]


def test_the_record_of_a_long_run_says_where_the_text_of_a_cut_call_is():
    call = {"id": "a", "function": {"name": "terminal", "arguments": _RAW[:3000]}}
    turn = cut_calls.cut_turn([call], save = lambda _text: ("out/7.txt", True), room_chars = 4000)
    said = {"role": "assistant", "content": "", "tool_calls": turn.calls}
    (exchange,) = turn_record._exchanges([said, *turn.results])
    assert turn_record._status(exchange) == "did not run, its text so far is in out/7.txt"


def test_the_saved_text_holds_no_keys(monkeypatch, tmp_path, go):
    _speak(monkeypatch, "tagged", refuses = True)
    key = "sk-unsloth-" + "b" * 32
    raw = json.dumps({"command": f"export KEY={key}\n{_PAGE[:2500]}{key}\n"})[:-2]
    payloads, _, _ = go([_reply("terminal", raw, "length"), _ANSWER])
    result = payloads[1]["messages"][-1]["content"]
    assert key not in str(payloads[1]["messages"]) and key not in _saved(tmp_path, result)


def test_other_chats_of_a_project_cannot_read_what_a_cut_call_wrote(monkeypatch, tmp_path, go):
    _speak(monkeypatch, "tagged", refuses = True)
    cut = _reply("terminal", _RAW[:3000], "length")
    payloads, _, _ = go([cut, _ANSWER], session_id = "project-7")
    said = payloads[1]["messages"][-1]["content"]
    assert "saved to" not in said and "ends with:" in said and not list(tmp_path.iterdir())
