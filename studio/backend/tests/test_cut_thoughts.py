# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A thought the window cut off goes on where it stopped, and nothing forces it shut."""

import json
import sys
from pathlib import Path

import pytest

from core.inference import llama_cpp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_cut_calls import _ANSWER, _QUESTION, _count, _reply, _run
from test_length_truncated_reasoning_continuation import _done, _finish, _make_backend, _sse, _usage


def _thought(name, steps):
    return "".join(f"In part {name}, step {n} leads to {n * 7 + 3}. " for n in range(steps))


def _cut(
    name,
    steps = 220,
    tokens = None,
):
    thought = _thought(name, steps)
    usage = _usage(tokens or len(thought) // 4)
    return [_sse({"reasoning_content": thought}), _finish("length"), usage, _done()]


@pytest.fixture(autouse = True)
def _resumes(monkeypatch):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_resumes_thoughts", True, raising = False)


def _open_thought(payload):
    last = payload["messages"][-1]
    assert payload["continue_final_message"] is True and payload["add_generation_prompt"] is False
    assert last["role"] == "assistant" and not last.get("content")
    return last["reasoning_content"]


@pytest.mark.parametrize("saved", [False, True], ids = ["temporary", "saved"])
def test_the_thought_goes_on_where_it_stopped(monkeypatch, tmp_path, saved):
    if saved:
        monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    payloads, events = _run(
        monkeypatch, tmp_path, [_cut("one", 260), _ANSWER], thread_id = "t" if saved else None
    )
    first, second = payloads
    kept = _open_thought(second)
    assert _thought("one", 260).strip().endswith(kept)
    assert 0.3 < len(kept) / len(_thought("one", 260)) < 0.9
    # The model is told nothing: the prompt is the request and its own thought.
    assert second["messages"][:-1] == first["messages"]
    assert not any("thinking_budget_tokens" in payload for payload in payloads)
    assert events[-1]["finish_reason"] == "stop" and "reasoning_checkpoint" not in events[-1]


def test_it_goes_on_through_many_cuts_in_a_small_window(monkeypatch, tmp_path):
    cuts = 12
    payloads, events = _run(monkeypatch, tmp_path, [*(_cut(f"p{n}") for n in range(cuts)), _ANSWER])
    assert len(payloads) == cuts + 1
    for n, payload in enumerate(payloads[1:]):
        # Always the newest part of the whole thought, and room left to go on in.
        assert _open_thought(payload).endswith(_thought(f"p{n}", 220).strip())
        assert _count(payload["messages"], None, payload["tools"]) < 4096 * 3 // 4
        assert "thinking_budget_tokens" not in payload
    assert events[-1]["finish_reason"] == "stop"


@pytest.mark.parametrize("window", [4096, 131072])
def test_a_thought_without_end_is_closed_once_for_the_answer(monkeypatch, tmp_path, window):
    tokens = window - 600
    streams = [_cut(f"p{n}", 220, tokens) for n in range(40)]
    payloads, _ = _run(monkeypatch, tmp_path, streams, window = window)
    budgets = [payload.get("thinking_budget_tokens") for payload in payloads]
    assert budgets[-1] and not any(budgets[:-1])
    # A small window gets as much thought as a larger one spends in the usual two continuations.
    resumed = len(payloads) - 2
    assert resumed == max(1, -(-llama_cpp._CUT_REPLY_TOKENS // tokens) - 1)


def test_a_thought_that_repeats_itself_is_not_taken_up_again(monkeypatch, tmp_path):
    line = "Wait, I should check the gap once more. "
    loop = [_sse({"reasoning_content": line * 300}), _finish("length"), _usage(3000), _done()]
    payloads, _ = _run(monkeypatch, tmp_path, [loop, _ANSWER])
    assert not any(message.get("reasoning_content") for message in payloads[1]["messages"])


def test_a_call_after_it_stays_one_message_with_the_whole_thought(monkeypatch, tmp_path):
    rest = "So the file has to be listed first."
    call = _reply("terminal", '{"command":"ls"}', "tool_calls", thought = rest, tokens = 40)
    ran = []
    payloads, _ = _run(monkeypatch, tmp_path, [_cut("one"), call, _ANSWER], ran = ran)
    kept = _open_thought(payloads[1])
    question, turn, result = payloads[2]["messages"][-3:]
    assert ran == [{"command": "ls"}]
    assert [question["role"], turn["role"], result["role"]] == ["user", "assistant", "tool"]
    assert turn["reasoning_content"] == kept + rest
    assert "continue_final_message" not in payloads[2]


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
        monkeypatch, tmp_path, [*calls, _cut("one", 150), _ANSWER], thread_id = "t", window = 4096
    )
    before, after = payloads[2]["messages"], payloads[3]["messages"]
    assert _open_thought(payloads[3])
    assert _count(after[:-1]) < _count(before)
    assert after[0]["content"] == before[0]["content"]


def test_the_callers_output_limit_still_ends_it(monkeypatch, tmp_path):
    payloads, events = _run(monkeypatch, tmp_path, [_cut("one", 220, 2000)], max_tokens = 2000)
    assert len(payloads) == 1
    assert "output allowance" in json.dumps(events)


def _final_pass(monkeypatch, tmp_path, streams, **kwargs):
    """No tool call left: the reply that has to be the answer."""
    monkeypatch.setattr(llama_cpp, "_MAX_CUT_CALLS_IN_A_ROW", 0)
    return _run(monkeypatch, tmp_path, streams, offered = (), **kwargs)


def test_the_final_reply_thinks_on_too(monkeypatch, tmp_path):
    cuts = 5
    payloads, events = _final_pass(
        monkeypatch, tmp_path, [*(_cut(f"p{n}") for n in range(cuts)), _ANSWER]
    )
    assert len(payloads) == cuts + 1
    for n, payload in enumerate(payloads[1:]):
        assert _open_thought(payload).endswith(_thought(f"p{n}", 220).strip())
        assert payload["messages"][:-1] == payloads[0]["messages"]
        assert _count(payload["messages"]) < 4096 * 3 // 4
    assert not any("thinking_budget_tokens" in payload for payload in payloads)
    assert events[-1]["finish_reason"] == "stop"
    text = [event["text"] for event in events if event.get("type") == "content"][-1]
    assert text.endswith("Finished.") and "at the end of p4" not in text


def test_a_final_thought_without_end_is_closed_once_for_the_answer(monkeypatch, tmp_path):
    payloads, _ = _final_pass(monkeypatch, tmp_path, [_cut(f"p{n}", 220, 3500) for n in range(40)])
    budgets = [payload.get("thinking_budget_tokens") for payload in payloads]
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
    streams = [*(_cut(f"p{n}", 220, 2500) for n in range(6)), [*answer, _done()]]
    payloads, texts, meta = _plain(monkeypatch, streams)
    assert len(payloads) == 7
    whole = "".join(_thought(f"p{n}", 220) for n in range(6))
    assert texts[-1] == f"<think>{whole}</think>Finished."
    # Each step only adds to the one before it, which is how a caller finds what is new.
    assert all(later.startswith(earlier) for earlier, later in zip(texts, texts[1:]))
    for n, payload in enumerate(payloads[1:]):
        assert _open_thought(payload).endswith(_thought(f"p{n}", 220).strip()[-4000:])
        assert payload["messages"][:-1] == payloads[0]["messages"]
        assert "thinking_budget_tokens" not in payload
    assert meta["finish_reason"] == "stop" and "reasoning_checkpoint" not in meta
    assert meta["usage"]["completion_tokens"] == 6 * 2500 + 5


def test_without_tools_a_thought_without_end_is_closed_once(monkeypatch):
    payloads, texts, meta = _plain(monkeypatch, [_cut(f"p{n}", 220, 3500) for n in range(40)])
    budgets = [payload.get("thinking_budget_tokens") for payload in payloads]
    assert budgets[-1] and not any(budgets[:-1])
    assert meta["finish_reason"] == "length"
    assert meta["usage"]["completion_tokens"] == 3500 * len(payloads)


def test_without_tools_an_uncut_reply_is_passed_on_as_it_came(monkeypatch):
    lines = [
        *(_sse({"reasoning_content": f"step {n} "}) for n in range(3)),
        *(_sse({"content": f"word {n} "}) for n in range(3)),
        _finish("length"),
        _usage(9),
        _done(),
    ]
    whole = "".join(lines)
    from core.inference.cut_thought import read_on

    def reopen(*_):
        raise AssertionError("an answer is not a thought")

    for size in (1, 7, 200, len(whole)):
        pieces = [whole[at : at + size] for at in range(0, len(whole), size)]
        assert "".join(read_on(pieces, reopen)) == whole


@pytest.mark.parametrize("cap, requests", [(2500, 1), (4000, 2)])
def test_without_tools_the_callers_output_limit_still_ends_it(monkeypatch, cap, requests):
    streams = [_cut("one", 220, 2500), _cut("two", 220, 1500), _ANSWER]
    payloads, _, meta = _plain(monkeypatch, streams, max_tokens = cap)
    assert len(payloads) == requests
    assert meta["usage"]["completion_tokens"] <= cap
    assert [payload["max_tokens"] for payload in payloads] == [cap, cap - 2500][:requests]


def test_the_thought_the_user_continues_is_taken_up_with_it(monkeypatch):
    begun = _thought("begun", 60)
    messages = [dict(_QUESTION), {"role": "assistant", "content": "", "reasoning_content": begun}]
    payloads, texts, _ = _plain(
        monkeypatch, [_cut("one"), _ANSWER], messages = messages, continue_final_message = True
    )
    assert [message["role"] for message in payloads[1]["messages"]] == ["user", "assistant"]
    assert (begun + _thought("one", 220)).strip().endswith(_open_thought(payloads[1]))
    assert texts[-1] == f"<think>{_thought('one', 220)}</think>Finished."
