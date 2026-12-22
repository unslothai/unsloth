# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool call the window cut off: the run goes on and what was written is kept."""

import json
import re
import sys
from pathlib import Path

import pytest

from core.inference import cut_calls, tools

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_length_truncated_reasoning_continuation import _done, _finish, _make_backend, _sse, _usage

_BODY = "".join(f'<p>row {n} \u2600 "quoted" \\ done</p>\n' for n in range(120))
_COMMAND = "cat > page.html <<'EOF'\n" + _BODY
_QUESTION = {"role": "user", "content": "Write page.html."}


def _reply(
    name,
    arguments,
    stop,
    call_id = "call_1",
    thought = "",
    tokens = 1948,
):
    call = {
        "index": 0,
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }
    thinking = [_sse({"reasoning_content": thought})] if thought else []
    return [*thinking, _sse({"tool_calls": [call]}), _finish(stop), _usage(tokens), _done()]


_ANSWER = [_sse({"content": "Finished."}), _finish("stop"), _done()]


def _count(
    messages,
    _system = None,
    tools = None,
    **_kwargs,
):
    return len(json.dumps([messages, tools], ensure_ascii = False)) // 4


def _run(
    monkeypatch,
    tmp_path,
    streams,
    *,
    window = 4096,
    offered = (tools.TERMINAL_TOOL,),
    ran = None,
    **kwargs,
):
    payloads = []
    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    if ran is not None:
        monkeypatch.setattr(
            tools, "execute_tool", lambda name, arguments, **_: ran.append(arguments) or "ok"
        )
    backend = _make_backend(monkeypatch, streams, payloads)
    backend._effective_context_length = window
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    kwargs.setdefault("messages", [dict(_QUESTION)])
    events = list(
        backend.generate_chat_completion_with_tools(
            tools = list(offered),
            context_overflow = "truncate_oldest",
            session_id = "cut",
            max_tool_iterations = 8,
            permission_mode = "off",
            sandbox_level = "low",
            **kwargs,
        )
    )
    return payloads, events


def _saved(tmp_path, content):
    return (tmp_path / re.search(r"is saved to (\S+\.txt)", content)[1]).read_text(encoding = "utf-8")


def test_the_run_goes_on_with_the_text_saved(monkeypatch, tmp_path):
    raw = json.dumps({"command": _COMMAND})
    ran = []
    payloads, events = _run(
        monkeypatch,
        tmp_path,
        [
            _reply("terminal", raw[:3000], "length"),
            _reply("terminal", '{"command":"ls"}', "tool_calls", "call_2"),
            _ANSWER,
        ],
        ran = ran,
    )
    assert len(payloads) == 3 and ran == [{"command": "ls"}]
    question, call, result = payloads[1]["messages"][-3:]
    assert question["content"] == _QUESTION["content"]
    # An ordinary exchange: no message in the user's name, and arguments every template can render.
    shown = json.loads(call["tool_calls"][0]["function"]["arguments"])["command"]
    assert _COMMAND.startswith(shown) and len(shown) < 260
    assert result["role"] == "tool" and result["tool_call_id"] == call["tool_calls"][0]["id"]
    assert result["content"].startswith("This call did not run")
    saved = _saved(tmp_path, result["content"])
    assert _COMMAND.startswith(saved) and len(saved) > 2200
    assert saved.rstrip("\n").splitlines()[-1] in result["content"]
    assert not (tmp_path / "page.html").exists()
    assert events[-1]["finish_reason"] == "stop"


def test_every_cut_is_continued_until_a_call_completes(monkeypatch, tmp_path):
    cuts = cut_limit()
    raw = json.dumps({"command": _COMMAND})
    streams = [_reply("terminal", raw[: 2000 + 40 * n], "length", f"call_{n}") for n in range(cuts)]
    done = _reply("terminal", '{"command":"ls"}', "tool_calls", "call_ok")
    ran = []
    payloads, events = _run(monkeypatch, tmp_path, [*streams, done, *streams, _ANSWER], ran = ran)
    assert len(payloads) == 2 * cuts + 2 and len(ran) == 1
    assert events[-1]["finish_reason"] == "stop"


def cut_limit():
    from core.inference.llama_cpp import _MAX_CUT_CALLS_IN_A_ROW
    return _MAX_CUT_CALLS_IN_A_ROW


def test_a_call_that_never_fits_ends_the_run(monkeypatch, tmp_path):
    raw = json.dumps({"command": _COMMAND})[:3000]
    streams = [_reply("terminal", raw, "length") for _ in range(cut_limit() + 1)]
    payloads, events = _run(monkeypatch, tmp_path, streams, ran = [])
    assert len(payloads) == cut_limit() + 1
    assert events[-1]["finish_reason"] == "length"


def test_the_next_reply_gets_half_the_window(monkeypatch, tmp_path):
    turns = []
    for n in range(4):
        call = {"name": "terminal", "arguments": json.dumps({"command": f"cat {n}"})}
        turns += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"old_{n}", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": f"old_{n}", "content": f"{n} result " * 230},
        ]
    messages = [{"role": "user", "content": "Read them."}, *turns, dict(_QUESTION)]
    raw = json.dumps({"command": _COMMAND})[:3000]
    payloads, _ = _run(
        monkeypatch,
        tmp_path,
        [_reply("terminal", raw, "length"), _ANSWER],
        messages = messages,
    )
    before, after = (_count(p["messages"], tools = p["tools"]) for p in payloads)
    assert before > 2048 >= after
    room = int(re.search(r"about ([\d,]+) characters", str(payloads[1]))[1].replace(",", ""))
    assert 0 < room


@pytest.mark.parametrize("window", [4096, 131072])
def test_room_for_a_reply_changes_only_after_a_cut(window):
    room = cut_calls.ReplyRoom(window)
    room.replied(window)
    assert room.tokens == window // 4 and room.percent(None) is None and room.percent(85) == 85
    room.replied(window // 3, cut = True)
    assert room.tokens == window // 2 and room.percent(None) == room.percent(85) == 50
    assert room.percent(40) == 40
    room.replied(100)
    room.replied(100)
    assert room.tokens == window // 4 and room.percent(None) is None


def test_the_end_of_a_long_thought_stays_with_the_cut_call(monkeypatch, tmp_path):
    thought = " ".join(f"idea{n}" for n in range(1200))
    raw = json.dumps({"command": _COMMAND})[:900]
    payloads, _ = _run(
        monkeypatch, tmp_path, [_reply("terminal", raw, "length", thought = thought), _ANSWER]
    )
    kept = payloads[1]["messages"][-2]["reasoning_content"]
    assert thought.endswith(kept) and kept.startswith("idea") and 900 < len(kept) <= 1024


def test_a_short_cut_call_is_shown_whole_and_not_saved(monkeypatch, tmp_path):
    raw = '{"command":"ls -la /data && echo \\u26'
    payloads, _ = _run(monkeypatch, tmp_path, [_reply("terminal", raw, "length"), _ANSWER])
    content = payloads[1]["messages"][-1]["content"]
    assert "ls -la /data && echo " in content and "saved" not in content
    assert not list(tmp_path.iterdir())


def test_nothing_is_saved_when_no_tool_can_read_it(monkeypatch, tmp_path):
    raw = json.dumps({"query": "word " * 900})[:3000]
    payloads, _ = _run(
        monkeypatch,
        tmp_path,
        [_reply("web_search", raw, "length"), _ANSWER],
        offered = (tools.WEB_SEARCH_TOOL,),
    )
    content = payloads[1]["messages"][-1]["content"]
    assert "ends with:" in content and "saved" not in content and not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["", "no_such_tool"])
def test_a_reply_cut_inside_the_name_is_not_continued_as_a_call(monkeypatch, tmp_path, name):
    payloads, _ = _run(monkeypatch, tmp_path, [_reply(name, "", "length"), _ANSWER])
    assert not any(m.get("tool_calls") for p in payloads[1:] for m in p["messages"])


def test_written_is_the_long_value_or_the_arguments_as_they_stand():
    raw = json.dumps({"command": _COMMAND})
    for end in range(400, 700):
        text = cut_calls.written(raw[:end])
        assert _COMMAND.startswith(text) and len(text) > 300
        assert _COMMAND.startswith(json.loads(cut_calls._opening(raw[:end]))["command"])
    edit = json.dumps({"path": "a.py", "edits": [{"old_string": "", "new_string": _BODY}]})
    assert _BODY.startswith(cut_calls.written(edit[:2000]))
    many = json.dumps({"rows": [f"value {n}" for n in range(200)]})[:900]
    assert cut_calls.written(many) == many


def test_calls_before_the_cut_one_keep_their_arguments():
    calls = [
        {"id": "a", "function": {"name": "terminal", "arguments": '{"command":"make"}'}},
        {"id": "b", "function": {"name": "terminal", "arguments": '{"command":"make te'}},
    ]
    turn = cut_calls.cut_turn(calls, save = lambda _text: (None, True))
    assert json.loads(turn.calls[0]["function"]["arguments"]) == {"command": "make"}
    assert [r["tool_call_id"] for r in turn.results] == ["a", "b"]
    assert all("did not run" in r["content"] for r in turn.results)
    assert "make te" in turn.results[1]["content"]


def test_keys_are_not_shown_or_saved(monkeypatch, tmp_path):
    key = "sk-unsloth-" + "b" * 32
    raw = json.dumps({"command": f"export KEY={key}\n" + _BODY + key + "\n"})[:-2]
    payloads, _ = _run(monkeypatch, tmp_path, [_reply("terminal", raw, "length"), _ANSWER])
    result = payloads[1]["messages"][-1]["content"]
    assert key not in str(payloads[1]["messages"]) and key not in _saved(tmp_path, result)


def test_a_project_folder_keeps_the_saved_text_out_of_git(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "_is_user_project_folder", lambda *_: True)
    raw = json.dumps({"command": _COMMAND})[:3000]
    _run(monkeypatch, tmp_path, [_reply("terminal", raw, "length"), _ANSWER])
    folder = tmp_path / tools._SPILL_DIR
    assert (folder / ".gitignore").read_text() == "*\n" and len(list(folder.glob("*.txt"))) == 1


def test_the_newest_exchange_alone_over_the_line_still_drops_the_older_ones():
    from core.inference.checkpoint import fit_checkpoint_context
    from core.inference.turn_record import TurnRecord

    def exchange(n, size):
        call = {"name": "terminal", "arguments": json.dumps({"command": f"step {n}"})}
        return [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"c{n}", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": f"c{n}", "name": "terminal", "content": "x" * size},
        ]

    messages = [dict(_QUESTION), *exchange(0, 1200), *exchange(1, 1200), *exchange(2, 12400)]
    fitted, report = fit_checkpoint_context(
        messages,
        context_length = 4096,
        max_tokens = None,
        count_tokens = _count,
        can_reset = True,
        turn_record = TurnRecord(lambda: messages),
    )
    assert report["fits"] and report["prompt_tokens_after"] < report["prompt_tokens_before"]
    assert fitted[-1] is messages[-1] and _count(fitted) < _count(messages) - 200
