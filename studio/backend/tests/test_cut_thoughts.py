# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A thought the window cut off: the model writes down where it is, and goes on from that and the
last part of its reasoning. Nothing forces the thought shut."""

import json
import sys
from pathlib import Path

import pytest

from core.inference import cut_thought, llama_cpp, tools
from core.inference.cut_thought import NOTES_TOKENS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_length_truncated_reasoning_continuation import _done, _finish, _make_backend, _sse, _usage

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
    kwargs.setdefault("max_tool_iterations", 8)
    events = list(
        backend.generate_chat_completion_with_tools(
            tools = list(offered),
            context_overflow = "truncate_oldest",
            session_id = "cut",
            permission_mode = "off",
            sandbox_level = "low",
            **kwargs,
        )
    )
    return payloads, events


def _thought(name, steps):
    return "".join(f"In part {name}, step {n} leads to {n * 7 + 3}. " for n in range(steps))


def _cut(
    name,
    steps = 220,
    tokens = None,
    notes = True,
):
    """A cut thought, and the notes the model makes of it when asked."""
    thought = _thought(name, steps)
    usage = _usage(tokens or len(thought) // 4)
    cut = [_sse({"reasoning_content": thought}), _finish("length"), usage, _done()]
    written = [_sse({"content": f"In part {name} "}), _sse({"content": "seven is the step."})]
    return [cut, [*written, _finish("stop"), _usage(9), _done()]] if notes else [cut]


@pytest.fixture(autouse = True)
def _resumes(monkeypatch):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_resumes_thoughts", True, raising = False)
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_thought_close", lambda _self: "\n</think>\n\n")


def _count_of_cut():
    return len(_thought("one", 220)) // 4


def _asks_for_notes(payload):
    return payload["messages"][-1]["content"].startswith("The context is almost full")


def _replies(payloads):
    """The requests for the reply itself, and those for the notes."""
    return (
        [payload for payload in payloads if not _asks_for_notes(payload)],
        [payload for payload in payloads if _asks_for_notes(payload)],
    )


def _goes_on(
    payload,
    name,
    steps = 220,
):
    """The last part of the thought that stands in a request that goes on after ``name``."""
    note, go_on = payload["messages"][-2:]
    assert [note["role"], go_on["role"]] == ["assistant", "user"]
    assert "continue_final_message" not in payload and "add_generation_prompt" not in payload
    assert go_on["content"] == llama_cpp._continue_after_length_message()
    notes, _, last = note["content"].partition(
        "\n\nThe last part of my reasoning before these notes:\n"
    )
    assert notes == f"In part {name} seven is the step."
    assert last and _thought(name, steps).strip().endswith(last)
    return last


@pytest.mark.parametrize("saved", [False, True], ids = ["temporary", "saved"])
def test_the_model_writes_down_where_it_is_and_goes_on(monkeypatch, tmp_path, saved):
    if saved:
        monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    payloads, events = _run(
        monkeypatch, tmp_path, [*_cut("one", 260, 3900), _ANSWER], thread_id = "t" if saved else None
    )
    first, asked, second = payloads
    # At the end of its own reply, so no message stands between the thought and the notes.
    own = asked["messages"][-1]
    assert own["role"] == "assistant" and asked["continue_final_message"] is True
    assert _thought("one", 260).strip().endswith(own["reasoning_content"])
    assert 0.5 < len(own["reasoning_content"]) / len(_thought("one", 260)) <= 1
    assert asked["messages"][:-1] == second["messages"][:-2] == first["messages"]
    assert asked["tools"] == first["tools"] and asked["tool_choice"] == "none"
    assert asked["max_tokens"] == NOTES_TOKENS
    assert 0.15 < len(_goes_on(second, "one", 260)) / len(_thought("one", 260)) < 0.4
    assert not any("thinking_budget_tokens" in payload for payload in payloads)
    assert events[-1]["finish_reason"] == "stop" and "reasoning_checkpoint" not in events[-1]


@pytest.mark.parametrize("wrong", ["refused", "nothing"])
def test_without_notes_the_last_half_of_the_thought_is_there(monkeypatch, tmp_path, wrong):
    class Refused:
        def __iter__(self):
            raise RuntimeError("llama-server returned 400")

    asked = Refused() if wrong == "refused" else [_finish("stop"), _done()]
    payloads, events = _run(
        monkeypatch, tmp_path, [*_cut("one", 260, 3900, notes = False), asked, _ANSWER]
    )
    note = payloads[-1]["messages"][-2]["content"]
    opening, _, last = note.partition("\n")
    assert opening == "Where I had got to:" and _thought("one", 260).strip().endswith(last)
    assert 0.35 < len(last) / len(_thought("one", 260)) < 0.7
    assert events[-1]["finish_reason"] == "stop"


def test_a_thought_the_template_drops_is_text_for_the_notes(monkeypatch, tmp_path):
    """DeepSeek, QwQ, SmolLM3 and others: the model would make notes of a thought it cannot see."""
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_thought_close", lambda _self: "")
    payloads, _events = _run(monkeypatch, tmp_path, [*_cut("one", 260, 3900), _ANSWER])
    own = payloads[1]["messages"][-1]
    thought, _, asked = own["content"].partition("\n\nThe context is almost full")
    assert asked and "reasoning_content" not in own
    assert _thought("one", 260).strip().endswith(thought)
    assert 0.5 < len(thought) / len(_thought("one", 260)) <= 1
    _goes_on(payloads[-1], "one", 260)


def test_it_goes_on_through_many_cuts_in_a_small_window(monkeypatch, tmp_path):
    cuts = 12
    streams = [stream for n in range(cuts) for stream in _cut(f"p{n}")]
    payloads, events = _run(monkeypatch, tmp_path, [*streams, _ANSWER])
    replies, asked = _replies(payloads)
    assert len(replies) == cuts + 1 and len(asked) == cuts
    for n, payload in enumerate(replies[1:]):
        # Only the newest notes, and room left to go on in.
        _goes_on(payload, f"p{n}")
        assert payload["messages"][:-2] == replies[0]["messages"]
        assert _count(payload["messages"], None, payload["tools"]) < 4096 * 3 // 4
        assert "thinking_budget_tokens" not in payload
    for before, payload in zip(replies, asked):
        # They are made from the notes before them too.
        assert payload["messages"][:-1] == before["messages"]
        assert _count(payload["messages"], None, payload["tools"]) + payload["max_tokens"] <= 4096
    assert events[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize("window", [4096, 131072])
def test_a_thought_without_end_is_closed_once_for_the_answer(monkeypatch, tmp_path, window):
    tokens = window - 600
    streams = [stream for n in range(40) for stream in _cut(f"p{n}", 220, tokens)]
    payloads, _ = _run(monkeypatch, tmp_path, streams, window = window)
    budgets = [payload.get("thinking_budget_tokens") for payload in _replies(payloads)[0]]
    assert budgets[-1] and not any(budgets[:-1])
    # A small window gets as much thought as a larger one spends in the usual two continuations.
    resumed = len(budgets) - 2
    assert resumed == max(1, -(-llama_cpp._CUT_REPLY_TOKENS // (tokens + 9)) - 1)


def test_a_thought_that_repeats_itself_is_not_taken_up_again(monkeypatch, tmp_path):
    line = "Wait, I should check the gap once more. "
    loop = [_sse({"reasoning_content": line * 300}), _finish("length"), _usage(3000), _done()]
    payloads, _ = _run(monkeypatch, tmp_path, [loop, _ANSWER])
    assert len(payloads) == 2 and not _asks_for_notes(payloads[1])
    assert len(payloads[1]["messages"][-2]["content"]) < 700


def test_a_call_after_it_runs_and_the_notes_stay(monkeypatch, tmp_path):
    rest = "So the file has to be listed first."
    call = _reply("terminal", '{"command":"ls"}', "tool_calls", thought = rest, tokens = 40)
    ran = []
    payloads, _ = _run(monkeypatch, tmp_path, [*_cut("one"), call, _ANSWER], ran = ran)
    *before, turn, result = payloads[3]["messages"]
    assert ran == [{"command": "ls"}] and before == payloads[2]["messages"]
    assert [turn["role"], result["role"]] == ["assistant", "tool"]
    assert turn["reasoning_content"] == rest


def test_cut_thoughts_leave_the_calls_the_user_allows(monkeypatch, tmp_path):
    cuts = [stream for n in range(9) for stream in _cut(f"p{n}")]
    call, ran = _reply("terminal", '{"command":"ls"}', "tool_calls", tokens = 40), []
    streams = [*cuts, call, _ANSWER]
    _run(monkeypatch, tmp_path, streams, ran = ran, max_tool_iterations = 1)
    assert ran == [{"command": "ls"}]


def test_older_results_make_room_for_it(monkeypatch, tmp_path):
    outputs = iter([" ".join(f"{name}{n}" for n in range(420)) for name in ("red", "blue")])
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    from core.inference import tools

    calls = [
        _reply("terminal", f'{{"command":"cat {n}"}}', "tool_calls", f"c{n}", tokens = 30)
        for n in range(2)
    ]
    monkeypatch.setattr(tools, "execute_tool", lambda *_a, **_k: next(outputs))
    payloads, _ = _run(
        monkeypatch, tmp_path, [*calls, *_cut("one", 150), _ANSWER], thread_id = "t", window = 4096
    )
    before, after = payloads[2]["messages"], payloads[4]["messages"]
    assert _goes_on(payloads[4], "one", 150)
    assert _count(after[:-2]) <= _count(before)
    assert after[0]["content"] == before[0]["content"]


def test_the_callers_output_limit_still_ends_it(monkeypatch, tmp_path):
    payloads, events = _run(monkeypatch, tmp_path, _cut("one", 220, 2000), max_tokens = 2000)
    assert len(payloads) == 1
    assert "output allowance" in json.dumps(events)


def _final_pass(monkeypatch, tmp_path, streams, **kwargs):
    """No tool call left: the reply that has to be the answer."""
    return _run(monkeypatch, tmp_path, streams, offered = (), **kwargs)


def test_the_final_reply_thinks_on_too(monkeypatch, tmp_path):
    cuts = 5
    streams = [stream for n in range(cuts) for stream in _cut(f"p{n}")]
    payloads, events = _final_pass(monkeypatch, tmp_path, [*streams, _ANSWER])
    replies, asked = _replies(payloads)
    assert len(replies) == cuts + 1 and len(asked) == cuts
    for n, payload in enumerate(replies[1:]):
        _goes_on(payload, f"p{n}")
        assert payload["messages"][:-2] == replies[0]["messages"]
        assert _count(payload["messages"]) < 4096 * 3 // 4
    assert not any("thinking_budget_tokens" in payload for payload in payloads)
    assert events[-1]["finish_reason"] == "stop"
    text = [event["text"] for event in events if event.get("type") == "content"][-1]
    assert text.endswith("Finished.") and "at the end of p4" not in text


def test_a_final_thought_without_end_is_closed_once_for_the_answer(monkeypatch, tmp_path):
    streams = [stream for n in range(40) for stream in _cut(f"p{n}", 220, 3500)]
    payloads, _ = _final_pass(monkeypatch, tmp_path, streams)
    budgets = [payload.get("thinking_budget_tokens") for payload in _replies(payloads)[0]]
    assert len(budgets) > 5 and budgets[-1] and not any(budgets[:-1])


def _plain(
    monkeypatch,
    streams,
    *,
    window = 4096,
    **kwargs,
):
    """A chat without tools."""
    payloads = []
    backend = _make_backend(monkeypatch, streams, payloads)
    backend._effective_context_length = window
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    kwargs.setdefault("messages", [dict(_QUESTION)])
    out = list(backend.generate_chat_completion(context_overflow = "truncate_oldest", **kwargs))
    texts = [part for part in out if isinstance(part, str)]
    return payloads, texts, [part for part in out if isinstance(part, dict)][-1]


def test_without_tools_the_reader_sees_one_thought(monkeypatch):
    answer = [_sse({"content": "Fin"}), _sse({"content": "ished."}), _finish("stop"), _usage(5)]
    cuts = [stream for n in range(6) for stream in _cut(f"p{n}", 220, 2500)]
    payloads, texts, meta = _plain(monkeypatch, [*cuts, [*answer, _done()]])
    replies, asked = _replies(payloads)
    assert len(replies) == 7 and len(asked) == 6
    whole = "\n\n".join(_thought(f"p{n}", 220) for n in range(6))
    assert texts[-1] == f"<think>{whole}</think>Finished."
    # Each step only adds to the one before it, which is how a caller finds what is new.
    assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))
    for n, payload in enumerate(replies[1:]):
        _goes_on(payload, f"p{n}")
        assert payload["messages"][:-2] == replies[0]["messages"]
        assert asked[n]["messages"][:-1] == replies[n]["messages"]
        assert "thinking_budget_tokens" not in payload
    assert meta["finish_reason"] == "stop" and "reasoning_checkpoint" not in meta
    assert meta["usage"]["completion_tokens"] == 6 * (2500 + 9) + 5


@pytest.mark.parametrize("saved", [False, True], ids = ["temporary", "saved"])
def test_without_tools_a_thought_without_end_is_closed_once(monkeypatch, saved):
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: saved)
    streams = [stream for n in range(40) for stream in _cut(f"p{n}", 220, 3500)]
    payloads, texts, meta = _plain(monkeypatch, streams, thread_id = "t" if saved else None)
    replies, asked = _replies(payloads)
    budgets = [payload.get("thinking_budget_tokens") for payload in replies]
    assert budgets[-1] and not any(budgets[:-1])
    assert meta["finish_reason"] == "length"
    assert meta["usage"]["completion_tokens"] == 3500 * len(replies) + 9 * len(asked)


@pytest.mark.parametrize("stop", ["stop", "length"])
def test_without_tools_a_reply_that_does_not_go_on_is_passed_on_as_it_came(stop):
    lines = [
        *(_sse({"reasoning_content": f"step {n} "}) for n in range(3)),
        *(_sse({"content": f"word {n} "}) for n in range(3)),
        _finish(stop),
        _usage(9),
        _done(),
    ]
    whole, asked = "".join(lines), []
    from core.inference.cut_thought import read_on

    for size in (1, 7, 200, len(whole)):
        pieces = [whole[at : at + size] for at in range(0, len(whole), size)]
        assert "".join(read_on(pieces, lambda *reply: asked.append(reply))) == whole
    said = ("step 0 step 1 step 2 ", "word 0 word 1 word 2 ")
    assert [reply[:2] for reply in asked] == ([said] * 4 if stop == "length" else [])


def _told(
    name,
    tokens = 2500,
    stop = "length",
):
    text = "".join(f"In part {name}, line {n} of the story.\n" for n in range(250))
    return text, [_sse({"content": text}), _finish(stop), _usage(tokens), _done()]


@pytest.mark.parametrize("thinks", [False, True], ids = ["answer", "thought and answer"])
def test_without_tools_a_long_answer_is_finished(monkeypatch, thinks):
    told = [_told(f"p{n}", stop = "length" if n < 6 else "stop") for n in range(7)]
    thought = _cut("one") if thinks else []
    payloads, texts, meta = _plain(monkeypatch, [*thought, *(stream for _, stream in told)])
    whole = "".join(text for text, _ in told)
    assert texts[-1].removeprefix(f"<think>{_thought('one', 220)}</think>") == whole
    assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))
    assert _count([{"content": whole}]) > 3 * 4096
    for payload, (text, _) in zip(payloads[2 * thinks + 1 :], told):
        last = payload["messages"][-1]
        assert payload["continue_final_message"] is True and last["role"] == "assistant"
        assert last["content"].startswith("In part p0, line 0") and last["content"].endswith(
            text[-1000:]
        )
        # The notes of a thought before it stay whole.
        assert _count(payload["messages"]) <= 4096 - 4096 // 4 * (1 - thinks) - 256 * thinks
    assert meta["finish_reason"] == "stop"
    assert meta["usage"]["completion_tokens"] == 7 * 2500 + thinks * (_count_of_cut() + 9)


def test_without_tools_a_request_that_adds_nothing_ends_the_answer(monkeypatch):
    """Some models write only markup a reader never sees once the answer is complete."""
    silent = [_sse({"content": ""}), _finish("length"), _usage(260), _done()]
    text, told = _told("p0")
    payloads, texts, meta = _plain(monkeypatch, [told, silent])
    assert len(payloads) == 2 and texts[-1] == text
    assert meta["finish_reason"] == "stop"
    assert meta["usage"]["completion_tokens"] == 2500 + 260


def test_without_tools_an_answer_without_end_stops(monkeypatch):
    payloads, _, meta = _plain(monkeypatch, [_told(f"p{n}", 3000)[1] for n in range(40)])
    assert meta["finish_reason"] == "length"
    assert len(payloads) == 1 + -(-llama_cpp._CUT_REPLY_TOKENS // 3000)


@pytest.mark.parametrize("cap, requests", [(2500, 1), (4000, 3)])
def test_without_tools_the_callers_output_limit_still_ends_it(monkeypatch, cap, requests):
    streams = [*_cut("one", 220, 2500), *_cut("two", 220, 1491), _ANSWER]
    payloads, _, meta = _plain(monkeypatch, streams, max_tokens = cap)
    assert len(payloads) == requests
    assert meta["usage"]["completion_tokens"] <= cap
    caps = [payload["max_tokens"] for payload in _replies(payloads)[0]]
    assert caps == [cap, cap - 2500 - 9][: len(caps)]


@pytest.mark.parametrize("path", ["loop", "final", "plain"])
def test_the_notes_leave_half_of_what_the_callers_limit_has_left(monkeypatch, tmp_path, path):
    streams, cap = [*_cut("one", 220, 2500), _ANSWER], {"max_tokens": 2600}
    if path == "plain":
        payloads = _plain(monkeypatch, streams, **cap)[0]
    else:
        run = _run if path == "loop" else _final_pass
        payloads = run(monkeypatch, tmp_path, streams, **cap)[0]
    assert [payload["max_tokens"] for payload in payloads] == [2600, 50, 100 - 9]


@pytest.mark.parametrize("cut", ["thought", "answer"])
def test_without_tools_a_refused_request_leaves_the_reply_as_it_was(monkeypatch, cut):
    class Refused:
        def __iter__(self):
            raise RuntimeError("llama-server returned 400: exceed_context_size_error")

    text, told = _told("p0")
    begun = _cut("one") if cut == "thought" else [told]
    shown = _thought("one", 220) if cut == "thought" else text
    _, texts, meta = _plain(monkeypatch, [*begun, Refused()])
    assert shown in texts[-1] and meta["finish_reason"] == "length"


def test_the_thought_the_user_continues_is_part_of_it(monkeypatch):
    begun = _thought("begun", 60)
    messages = [dict(_QUESTION), {"role": "assistant", "content": "", "reasoning_content": begun}]
    payloads, texts, _ = _plain(
        monkeypatch, [*_cut("one"), _ANSWER], messages = messages, continue_final_message = True
    )
    first, asked, second = payloads
    assert [message["role"] for message in asked["messages"]] == ["user", "assistant"]
    assert (
        (begun + _thought("one", 220)).strip().endswith(asked["messages"][-1]["reasoning_content"])
    )
    assert [message["role"] for message in second["messages"]] == ["user", "assistant", "user"]
    _goes_on(second, "one")
    assert texts[-1] == f"<think>{_thought('one', 220)}</think>Finished."


def _asks_and_calls(
    monkeypatch,
    tmp_path,
    streams,
    output = None,
    **kwargs,
):
    """A question of about 1,500 tokens, tools, and what each call returns."""
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    from core.inference import tools
    from core.rag import conversation_archive

    monkeypatch.setattr(conversation_archive, "enabled", lambda: False)
    if output is not None:
        monkeypatch.setattr(tools, "execute_tool", lambda *_a, **_k: output)
    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    question = {"role": "user", "content": "Write words.py. " + _thought("the task", 125)}
    return _run(monkeypatch, tmp_path, streams, messages = [question], **kwargs)


def _calls(n, thought = "The file has to be read."):
    return _reply("terminal", f'{{"command":"cat {n}"}}', "tool_calls", f"c{n}", thought, 30)


def test_its_last_part_goes_first_once_the_model_went_on(monkeypatch, tmp_path):
    """Else the prompt stays full for the rest of the run, and no result has room."""
    result = "\n".join(f"line {n} of the listing" for n in range(60))
    payloads, events = _asks_and_calls(
        monkeypatch, tmp_path, [*_cut("one", 230), _calls(1), _ANSWER], result, thread_id = "t"
    )
    went_on, after = payloads[2]["messages"], payloads[3]["messages"]
    assert _goes_on(payloads[2], "one", 230)
    assert after[: len(went_on) - 2] == went_on[:-2]
    note, go_on, _call, shown = after[-4:]
    assert note == {"role": "assistant", "content": "In part one seven is the step."}
    assert go_on == went_on[-1] and shown["content"].startswith(result[:600])
    assert events[-1]["finish_reason"] == "stop"


def test_it_stays_while_the_window_has_room(monkeypatch, tmp_path):
    payloads, _ = _asks_and_calls(
        monkeypatch,
        tmp_path,
        [*_cut("one", 230), _calls(1), _ANSWER],
        "ok",
        thread_id = "t",
        window = 32768,
    )
    assert payloads[3]["messages"][:-2] == payloads[2]["messages"]


@pytest.mark.parametrize("saved", [False, True], ids = ["temporary", "saved"])
def test_a_later_cut_thought_goes_on_in_a_prompt_that_was_full(monkeypatch, tmp_path, saved):
    """Newer notes take the place of older ones, and the calls between make room like any other."""
    result = "\n".join(f"line {n} of the listing" for n in range(60))
    streams = [*_cut("one", 230)]
    for n in range(3):
        streams += [_calls(2 * n), _calls(2 * n + 1), *_cut(f"p{n}", 90)]
    payloads, events = _asks_and_calls(
        monkeypatch, tmp_path, [*streams, _ANSWER], result, thread_id = "t" if saved else None
    )
    assert events[-1]["finish_reason"] == "stop"
    replies, asked = _replies(payloads)
    assert len(asked) == 4 and len(payloads) == len(streams) + 1
    for payload in replies:
        # A quarter of the window is left for the thought and the answer.
        assert _count(payload["messages"], None, payload["tools"]) <= 3072 + 64
        assert payload["messages"][0]["content"].startswith("Write words.py.")
    for n in range(3):
        _goes_on(
            [p for p in replies if f"In part p{n} seven" in json.dumps(p["messages"])][0],
            f"p{n}",
            90,
        )


@pytest.mark.parametrize("window", [4096, 131072])
def test_room_for_a_reply_changes_only_after_a_cut(window):
    room = cut_thought.ReplyRoom(window)
    room.replied(window)
    assert room.tokens == window // 4 and room.percent(None) is None and room.percent(85) == 85
    room.replied(window // 3, cut = True)
    assert room.tokens == window // 2 and room.percent(None) == room.percent(85) == 50
    assert room.percent(40) == 40
    room.replied(100)
    room.replied(100)
    assert room.tokens == window // 4 and room.percent(None) is None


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
