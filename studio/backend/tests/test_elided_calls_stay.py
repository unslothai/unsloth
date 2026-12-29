# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A call shown with its arguments elided is still in the prompt: not archived, not counted as dropped."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytest

from core.inference import llama_cpp, tools
from core.inference.context_window import (
    Shortened,
    compact_completed_tool_arguments,
    compact_newest_tool_arguments,
    evicted_messages,
)
from core.rag import conversation_archive
from state import tool_policy
from state.tool_approvals import (
    DECISION_ANSWERED,
    DECISION_CONNECTION_CHANGED,
    DECISION_EXPIRED,
    DECISION_UNATTENDED,
    denied_tool_message,
)
from test_llama_cpp_tool_loop import _done, _finish, _make_backend, _sse, _tool_call_sse
from test_turn_record import loop

_CODE = "# inspect the records\n" * 200


def _exchange(call_id, code, result):
    function = {"name": "python", "arguments": json.dumps({"code": code})}
    return [
        {
            "role": "assistant",
            "tool_calls": [{"id": call_id, "type": "function", "function": function}],
        },
        {"role": "tool", "name": "python", "tool_call_id": call_id, "content": result},
    ]


def _history(old = "old "):
    return [
        {"role": "user", "content": old * 900},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "Inspect the source."},
        *_exchange("one", _CODE, "Three records."),
        {"role": "assistant", "content": "There are three."},
        {"role": "user", "content": "List them."},
    ]


def test_an_elided_call_is_not_taken_for_dropped():
    branch = _history()
    shown, count = compact_completed_tool_arguments(branch)
    assert count == 1 and shown[3] is not branch[3]
    assert evicted_messages(branch, shown) == [] == evicted_messages(shown, branch)
    # The two oldest left, the elided call did not.
    boundary = llama_cpp._boundary_metadata(shown[2:], branch)
    assert boundary["boundary_messages"] == 2
    assert boundary["boundary_anchor"] == llama_cpp._anchor_text(branch[2])


def test_the_notes_of_a_dropped_long_call_stand_for_no_message():
    calls = [_exchange(f"n{n}", f"# step {n}\n{_CODE}", f"step {n} done") for n in range(6)]
    record, prompts, resets = loop("Inspect the source.", calls)
    notes = [message for prompt in prompts for message in prompt if record.owns(message)]
    assert resets and notes and not any(isinstance(message, Shortened) for message in notes)


def _count(messages, *_args, **_kwargs):
    return 300 + sum(len(json.dumps(m)) // 4 for m in messages)


def _loop(
    monkeypatch,
    streams,
    messages,
    window,
    result,
    context_overflow = "truncate_oldest",
    **kwargs,
):
    archived, payloads = [], []
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    monkeypatch.setattr(llama_cpp, "_search_recall", lambda *_a, **_k: None)
    answers = {"enabled": True, "can_archive": False, "reachable": True, "note_branch": None}
    for name, answer in answers.items():
        monkeypatch.setattr(conversation_archive, name, lambda *_a, answer = answer, **_k: answer)
    monkeypatch.setattr(
        conversation_archive,
        "archive_turns",
        lambda _id, gone, **_k: archived.append(list(gone)) or 1,
    )
    monkeypatch.setattr(tools, "execute_tool", lambda *_a, **_k: result)
    backend = _make_backend(monkeypatch, streams, payloads)
    backend._effective_context_length, backend._supports_tools = window, True
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    events = list(
        backend.generate_chat_completion_with_tools(
            messages = messages,
            tools = [tools.PYTHON_TOOL],
            context_overflow = context_overflow,
            thread_id = "t",
            max_tool_iterations = 12,
            **kwargs,
        )
    )
    return archived, payloads, events


def _code(messages):
    calls = [c for m in messages for c in m.get("tool_calls") or ()]
    return {c["id"]: json.loads(c["function"]["arguments"])["code"] for c in calls}


def _round(*codes, thought = ""):
    calls = [
        _tool_call_sse("python", {"code": code}, call_id, index = index)
        for index, (call_id, code) in enumerate(codes)
    ]
    thoughts = [_sse({"reasoning_content": thought})] if thought else []
    return [*thoughts, *calls, _finish("tool_calls"), _done()]


_ANSWER = [_sse({"content": "Done."}), _done()]
# Leaves no room even without the older turns, so the older calls are elided.
_LARGE = _round(("large", "# inspect the records\n" * 480))


@pytest.mark.parametrize("policy", ["rolling", "checkpoint"])
def test_a_call_elided_in_an_earlier_turn_keeps_its_place(monkeypatch, policy):
    streams = [_LARGE, *(_round((f"new-{n}", f"print({n})")) for n in range(8)), _ANSWER]
    archived, payloads, _ = _loop(
        monkeypatch, streams, _history(), 4096, "record\n" * 250, context_policy = policy
    )
    assert any(len(_code(p["messages"]).get("one", _CODE)) < 200 for p in payloads), "never elided"
    assert next(_code(gone)["one"] for gone in archived if "one" in _code(gone)) == _CODE


def test_the_saved_boundary_does_not_count_an_elided_call(monkeypatch):
    streams = [_LARGE, *(_round((f"new-{n}", f"print({n})")) for n in range(8)), _ANSWER]
    history = _history()
    _, payloads, events = _loop(
        monkeypatch, streams, history, 4096, "record\n" * 100, context_policy = "rolling"
    )
    assert len(_code(payloads[-1]["messages"])["one"]) < 200, "never elided"
    (cut,) = [
        e for e in events if e.get("type") == "context_truncated" and "boundary_messages" in e
    ]
    # One more, and the next message drops the whole turn of that call, four messages that fit.
    assert cut["boundary_messages"] == cut["dropped_messages"] == 2
    assert cut["boundary_anchor"] == llama_cpp._anchor_text(history[2])


@pytest.mark.parametrize("policy", ["rolling", "checkpoint"])
@pytest.mark.parametrize("window", [4608, 5120, 6144])
def test_every_call_of_a_batch_is_archived_whole(monkeypatch, window, policy):
    batch = [(f"new-{n}", f"{_CODE}# {n}") for n in range(3)]
    streams = [_round(*batch), *(_round((f"last-{n}", f"print({n})")) for n in range(5)), _ANSWER]
    archived, payloads, _ = _loop(
        monkeypatch,
        streams,
        [{"role": "user", "content": "Extract all."}],
        window,
        "Records.\n" * 250,
        context_policy = policy,
    )
    assert len(_code(payloads[1]["messages"])["new-0"]) < 200, "never elided"
    saved = {}
    for gone in archived:
        for call_id, code in _code(gone).items():
            saved.setdefault(call_id, code)
    assert {call_id: saved.get(call_id) for call_id, _ in batch} == dict(batch)


def test_a_batch_after_a_long_thought_is_archived_whole_and_once(monkeypatch):
    thought = " ".join(f"step{n}" for n in range(1000))
    batch = [(f"new-{n}", f"print({n})") for n in range(3)]
    streams = [
        _round(*batch, thought = thought),
        *(_round((f"last-{n}", f"print({n})")) for n in range(5)),
        _ANSWER,
    ]
    archived, payloads, _ = _loop(
        monkeypatch,
        streams,
        [{"role": "user", "content": "Extract all."}],
        4608,
        "Records.\n" * 250,
        context_policy = "checkpoint",
    )
    (shown,) = [m for m in payloads[1]["messages"] if m.get("tool_calls")]
    assert len(shown.get("reasoning_content") or "") < 700, "never cut"
    assert [call["id"] for call in shown["tool_calls"]] == [call_id for call_id, _ in batch]
    whole = [m for gone in archived for m in gone if m.get("reasoning_content") == thought]
    assert whole, "archived as cut"
    assert [call["id"] for call in whole[0]["tool_calls"]] == [call_id for call_id, _ in batch]


def test_the_notes_after_a_reset_show_a_declined_long_call_in_short(monkeypatch):
    verdicts = iter(["allow", "allow", "deny"])
    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", lambda **_k: True)
    monkeypatch.setattr(llama_cpp, "wait_tool_decision", lambda *_a, **_k: next(verdicts, "allow"))
    streams = [_round((f"new-{n}", _CODE if n == 2 else f"print({n})")) for n in range(6)]
    _, payloads, _ = _loop(
        monkeypatch,
        [*streams, _ANSWER],
        [{"role": "user", "content": "Extract all."}],
        4096,
        "record 17 of the set\n" * 102,
        context_policy = "checkpoint",
        confirm_tool_calls = True,
        session_id = "s",
    )
    sent = payloads[-1]["messages"]
    code = _code(sent)
    assert "new-0" not in code, "never reset"
    assert "refused before it ran" in code["new-2"] and _CODE not in code["new-2"]
    assert any("did not run" in str(m.get("content")) for m in sent if m["role"] == "tool")


def _declined(
    monkeypatch,
    code,
    window,
    verdict = "deny",
):
    verdicts = iter([verdict])
    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", lambda **_k: True)
    monkeypatch.setattr(llama_cpp, "wait_tool_decision", lambda *_a, **_k: next(verdicts, "allow"))
    _, payloads, _ = _loop(
        monkeypatch,
        [_round(("new-0", code)), _round(("new-1", "print(1)")), _ANSWER],
        [{"role": "user", "content": "Extract all."}],
        window,
        "1",
        confirm_tool_calls = True,
        session_id = "s",
    )
    return [_code(payload["messages"])["new-0"] for payload in payloads[1:]]


def test_a_declined_call_stays_whole_while_there_is_room(monkeypatch):
    # The marker in its place came back as the next command of a small model.
    assert _declined(monkeypatch, _CODE, 32768) == [_CODE, _CODE]


def test_a_declined_call_without_room_is_shortened(monkeypatch):
    first, second = _declined(monkeypatch, _CODE * 3, 4096)
    assert "refused before it ran" in first and first == second


def test_a_declined_call_gives_way_once_later_results_fill_the_window(monkeypatch):
    verdicts = iter(["deny"])
    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", lambda **_k: True)
    monkeypatch.setattr(llama_cpp, "wait_tool_decision", lambda *_a, **_k: next(verdicts, "allow"))
    code = _CODE + _CODE[:2200]
    streams = [_round((f"new-{n}", f"print({n})" if n else code)) for n in range(8)]
    _, payloads, _ = _loop(
        monkeypatch,
        [*streams, _ANSWER],
        [{"role": "user", "content": "Extract all."}],
        4096,
        "record\n" * 250,
        context_overflow = "error",
        confirm_tool_calls = True,
        session_id = "s",
    )
    assert _code(payloads[1]["messages"])["new-0"] == code
    assert "refused before it ran" in _code(payloads[-1]["messages"])["new-0"]
    assert max(_count(payload["messages"]) for payload in payloads) <= 4096


@pytest.mark.parametrize(
    "reason",
    [DECISION_ANSWERED, DECISION_EXPIRED, DECISION_UNATTENDED, DECISION_CONNECTION_CHANGED],
)
def test_a_call_that_was_not_allowed_is_never_shown_as_run(reason):
    pair = _exchange("one", _CODE, denied_tool_message(reason))
    assert compact_completed_tool_arguments(pair) == (pair, 0)
    shown, count = compact_completed_tool_arguments(pair, declined = True)
    assert count == 1 and "refused before it ran" in _code(shown)["one"]


def test_finished_calls_give_way_before_a_declined_one():
    messages = [
        *_exchange("ran", _CODE, "Three records."),
        *_exchange("declined", _CODE, denied_tool_message(DECISION_ANSWERED)),
    ]
    sizes = []

    def fits(shown):
        sizes.append(sum(len(code) > 1000 for code in _code(shown).values()))
        return sizes[-1] <= 1

    shown, count = compact_newest_tool_arguments(messages, tokens_to_free = 1, fits = fits)
    assert count == 1 and _code(shown)["declined"] == _CODE != _code(shown)["ran"]


def test_the_notes_show_a_short_declined_call_whole(monkeypatch):
    code = "print('records')  # " + "x" * 300
    verdicts = iter(["allow", "allow", "deny"])
    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", lambda **_k: True)
    monkeypatch.setattr(llama_cpp, "wait_tool_decision", lambda *_a, **_k: next(verdicts, "allow"))
    streams = [_round((f"new-{n}", code if n == 2 else f"print({n})")) for n in range(6)]
    _, payloads, _ = _loop(
        monkeypatch,
        [*streams, _ANSWER],
        [{"role": "user", "content": "Extract all."}],
        4096,
        "record 17 of the set\n" * 102,
        context_policy = "checkpoint",
        confirm_tool_calls = True,
        session_id = "s",
    )
    shown = [_code(payload["messages"]) for payload in payloads]
    after_reset = [c for c in shown if "new-0" not in c and "new-2" in c]
    assert after_reset, "never reset"
    assert all(c["new-2"] == code for c in after_reset)


def test_a_model_that_sends_one_declined_call_for_ever_has_to_answer(monkeypatch):
    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", lambda **_k: True)
    monkeypatch.setattr(llama_cpp, "wait_tool_decision", lambda *_a, **_k: "deny")
    streams = [*(_round((f"new-{n}", _CODE)) for n in range(10)), _ANSWER]
    _, payloads, events = _loop(
        monkeypatch,
        streams,
        [{"role": "user", "content": "Extract all."}],
        32768,
        "1",
        confirm_tool_calls = True,
        session_id = "s",
    )
    assert len(payloads) == 11 and payloads[-1].get("tool_choice") in (None, "none")
    assert sum(event.get("type") == "tool_end" for event in events) == 10
