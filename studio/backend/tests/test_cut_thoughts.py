# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A thought the window cut off: the model writes down where it is and goes on. Nothing forces it shut."""

import json
import sys
from pathlib import Path

import pytest

from core.inference import compaction_transcript, context_window, cut_thought, llama_cpp, tools
from core.rag import conversation_archive

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_length_truncated_reasoning_continuation import _done, _finish, _make_backend, _sse, _usage

_QUESTION = {"role": "user", "content": "Write page.html."}
_ANSWER = [
    _sse({"content": "Fin"}),
    _sse({"content": "ished."}),
    _finish("stop"),
    _usage(5),
    _done(),
]
_PATHS = pytest.mark.parametrize("path", ["loop", "final", "plain"])
_SAVED = pytest.mark.parametrize("thread", [None, "t"], ids = ["temporary", "saved"])


def _count(
    messages,
    _system = None,
    tools = None,
    **_kwargs,
):
    return len(json.dumps([messages, tools], ensure_ascii = False)) // 4


class _Refused:
    def __iter__(self):
        raise RuntimeError("llama-server returned 400: exceed_context_size_error")


@pytest.fixture
def ask(monkeypatch, tmp_path):
    """Runs a request with scripted replies: its payloads, its events, and the text a reader ends with."""
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_resumes_thoughts", True, raising = False)
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_thought_close", lambda _self: "\n</think>\n\n")
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda thread, *_a, **_k: bool(thread))
    monkeypatch.setattr(llama_cpp, "_keeps_compaction_boundary", bool)
    monkeypatch.setattr(conversation_archive, "enabled", lambda: False)
    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))

    def run(
        path,
        streams,
        window = 4096,
        **kwargs,
    ):
        payloads = []
        backend = _make_backend(monkeypatch, streams, payloads)
        backend._effective_context_length = window
        monkeypatch.setattr(backend, "count_chat_tokens", _count)
        kwargs = {"messages": [dict(_QUESTION)], "context_overflow": "truncate_oldest", **kwargs}
        if path == "plain":
            events = list(backend.generate_chat_completion(**kwargs))
            return payloads, events, [part for part in events if isinstance(part, str)][-1]
        kwargs = {
            "max_tool_iterations": 8,
            "permission_mode": "off",
            "sandbox_level": "low",
            "session_id": "cut",
            **kwargs,
        }
        kwargs.setdefault("tools", [tools.TERMINAL_TOOL] if path == "loop" else [])
        events = list(backend.generate_chat_completion_with_tools(**kwargs))
        said = [event["text"] for event in events if event.get("type") == "content"]
        return payloads, events, "".join(said) if path == "loop" else said[-1]

    return run


def _thought(name, steps = 220):
    return "".join(f"In part {name}, step {n} leads to {n * 7 + 3}. " for n in range(steps))


def _cut(
    name,
    steps = 220,
    tokens = None,
):
    """A thought cut by the window, and the notes the model then writes of it."""
    usage = _usage(tokens or len(_thought(name, steps)) // 4)
    written = [_sse({"content": f"In part {name} "}), _sse({"content": "seven is the step."})]
    return [
        [_sse({"reasoning_content": _thought(name, steps)}), _finish("length"), usage, _done()],
        [*written, _finish("stop"), _usage(9), _done()],
    ]


def _cuts(count, tokens = None):
    return [stream for n in range(count) for stream in _cut(f"p{n}", 220, tokens)]


def _call(n, thought = "The file has to be read."):
    function = {"name": "terminal", "arguments": f'{{"command":"cat {n}"}}'}
    call = {"index": 0, "id": f"c{n}", "type": "function", "function": function}
    thinking, calls = _sse({"reasoning_content": thought}), _sse({"tool_calls": [call]})
    return [thinking, calls, _finish("tool_calls"), _usage(30), _done()]


def _told(
    name,
    tokens = 2500,
    stop = "length",
):
    text = "".join(f"In part {name}, line {n} of the story.\n" for n in range(250))
    return text, [_sse({"content": text}), _finish(stop), _usage(tokens), _done()]


def _replies(payloads):
    """The requests for a reply, and those for notes."""
    asked = [p for p in payloads if "The context is almost full" in str(p["messages"][-1])]
    return [p for p in payloads if p not in asked], asked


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


@_SAVED
@pytest.mark.parametrize("shown", [True, False], ids = ["shown", "dropped by the template"])
def test_the_model_writes_down_where_it_is_and_goes_on(monkeypatch, ask, thread, shown):
    if not shown:
        monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_thought_close", lambda _self: "")
    whole = _thought("one", 260)
    payloads, events, _ = ask("loop", [*_cut("one", 260, 3900), _ANSWER], thread_id = thread)
    first, asked, second = payloads
    own = asked["messages"][-1]
    thought = own["reasoning_content"] if shown else own["content"].partition("\n\nThe context")[0]
    assert own["role"] == "assistant" and ("reasoning_content" in own) == shown
    # Not all of it: the notes need room.
    assert whole.strip().endswith(thought) and 0.5 < len(thought) / len(whole) < 0.95
    assert asked["messages"][:-1] == second["messages"][:-2] == first["messages"]
    assert asked["tools"] == first["tools"] and asked["tool_choice"] == "none"
    assert asked["continue_final_message"] is True
    assert asked["max_tokens"] == cut_thought.NOTES_TOKENS
    assert 0.15 < len(_goes_on(second, "one", 260)) / len(whole) < 0.4
    assert not any("thinking_budget_tokens" in payload for payload in payloads)
    assert events[-1]["finish_reason"] == "stop" and "reasoning_checkpoint" not in events[-1]


@pytest.mark.parametrize("notes", [_Refused(), [_finish("stop"), _done()]], ids = ["refused", "none"])
def test_without_notes_the_last_half_of_the_thought_is_there(ask, notes):
    payloads, events, _ = ask("loop", [_cut("one", 260, 3900)[0], notes, _ANSWER])
    opening, _, last = payloads[-1]["messages"][-2]["content"].partition("\n")
    assert opening == "Where I had got to:" and _thought("one", 260).strip().endswith(last)
    assert 0.35 < len(last) / len(_thought("one", 260)) < 0.7
    assert events[-1]["finish_reason"] == "stop"


@_PATHS
def test_a_model_whose_template_does_not_say_that_it_thinks_goes_on_too(monkeypatch, ask, path):
    silent = property(lambda _self: False, lambda _self, _value: None)
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_supports_reasoning", silent, raising = False)
    payloads, _, _ = ask(path, [*_cut("one", 220, 3000), _ANSWER])
    _goes_on(payloads[2], "one")


@_PATHS
def test_it_goes_on_through_many_cuts_in_a_small_window(ask, path):
    payloads, events, text = ask(path, [*_cuts(12), _ANSWER])
    replies, asked = _replies(payloads)
    assert len(replies) == 13 and len(asked) == 12
    for n, payload in enumerate(replies[1:]):
        _goes_on(payload, f"p{n}")
        assert payload["messages"][:-2] == replies[0]["messages"]
        assert asked[n]["messages"][:-1] == replies[n]["messages"]
        assert _count(payload["messages"], None, payload.get("tools")) < 4096 * 3 // 4
        used = _count(asked[n]["messages"], None, asked[n].get("tools"))
        assert used + asked[n]["max_tokens"] <= 4096
    assert not any("thinking_budget_tokens" in payload for payload in payloads)
    assert events[-1]["finish_reason"] == "stop" and "reasoning_checkpoint" not in events[-1]
    assert text.endswith("Finished.")
    # The meter in the chat shows what the window holds, not all that was written.
    usage = events[-1]["usage"]
    assert usage["context_tokens"] == usage["prompt_tokens"] + 5 < usage["completion_tokens"]
    if path != "loop":
        whole = "\n\n".join(_thought(f"p{n}") for n in range(12))
        assert text == f"<think>{whole}</think>Finished."
        spent = sum(len(_thought(f"p{n}")) // 4 + 9 for n in range(12)) + 5
        assert events[-1]["usage"]["completion_tokens"] == spent


@pytest.mark.parametrize(
    "path, window", [("loop", 4096), ("loop", 131072), ("final", 4096), ("plain", 4096)]
)
def test_a_thought_without_end_is_closed_once_for_the_answer(ask, path, window):
    tokens = window - 600
    payloads, events, _ = ask(path, _cuts(40, tokens), window)
    replies, asked = _replies(payloads)
    budgets = [payload.get("thinking_budget_tokens") for payload in replies]
    assert budgets[-1] and not any(budgets[:-1])
    # A small window gets as much thought as a larger one spends in the usual two continuations.
    assert len(asked) == max(2, -(-llama_cpp._CUT_REPLY_TOKENS // (tokens + 9)))
    assert events[-1]["finish_reason"] == "length"
    assert events[-1]["usage"]["completion_tokens"] == tokens * len(replies) + 9 * len(asked)


@_PATHS
def test_a_thought_that_repeats_itself_is_not_taken_up_again(ask, path):
    line = "Wait, I should check the gap once more. "
    loop = [_sse({"reasoning_content": line * 300}), _finish("length"), _usage(3000), _done()]
    payloads, _, text = ask(path, [loop, _ANSWER])
    assert not _replies(payloads)[1] and len(json.dumps(payloads[-1]["messages"])) < 1500
    # With tools it starts afresh from a short note.
    assert len(payloads) == 1 + (path != "plain") and text.endswith("Finished.") == (
        path != "plain"
    )


@_PATHS
def test_older_turns_make_room_for_it(ask, path):
    turns = [
        {"role": "user", "content": "And this?"},
        {"role": "assistant", "content": "so " * 480},
    ]
    told = {"role": "user", "content": "Please remember that my ferry leaves at 9:40 on Friday."}
    messages = [told, *turns[1:], *turns * 7, _QUESTION]
    payloads, events, text = ask(path, [*_cuts(3, 700), _ANSWER], messages = messages)
    replies, _ = _replies(payloads)
    assert len(replies) == 4 and text.endswith("Finished.")
    # In the tool loop by a compaction the chat is told of, so what went is archived.
    seen = any(isinstance(event, dict) and event["type"] == "context_truncated" for event in events)
    assert seen or path != "loop"
    for payload in replies[1:]:
        assert _QUESTION in payload["messages"][:-2]
        # A chat without an archive keeps what the user said, and not what Studio did.
        kept = str(payload["messages"][0]["content"])
        assert "ferry leaves at 9:40" in kept and "previous turn" not in kept
        assert _count(payload["messages"], None, payload.get("tools")) <= 4096 - 256
    streams = [*_cuts(3, 700), _ANSWER]
    payloads, _, _ = ask(path, streams, messages = messages, context_policy = "rolling")
    assert "ferry" not in str(payloads[-1]["messages"])


@_SAVED
def test_only_what_is_in_the_way_makes_room_on_the_final_pass(ask, thread):
    """No compaction follows there that would note what the calls had returned."""
    function = {"name": "terminal", "arguments": '{"command":"cat a"}'}
    ran = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "a", "type": "function", "function": function}],
        },
        {"role": "tool", "tool_call_id": "a", "name": "terminal", "content": "row " * 2400},
    ]
    go_on = {"role": "user", "content": llama_cpp._continue_after_length_message()}
    before = [_QUESTION, {"role": "assistant", "content": "so " * 1650}, go_on, *ran]
    streams = [*_cut("one", 60), *_cut("two", 170), _ANSWER]
    payloads, _, _ = ask("final", streams, messages = before, thread_id = thread)
    # What went at the first cut stays away: at the second it would take the result with it.
    for payload in (payloads[2], payloads[4]):
        assert [message["role"] for message in payload["messages"]] == [
            *("user", "assistant", "tool", "assistant", "user")
        ]


@_PATHS
def test_the_notes_leave_half_of_what_the_callers_limit_has_left(ask, path):
    limits = {"max_tokens": 2600, "thinking_budget_tokens": 2000}
    payloads, _, _ = ask(path, [*_cut("one", 220, 2500), _ANSWER], **limits)
    assert [payload["max_tokens"] for payload in payloads] == [2600, 50, 100 - 9]
    # The budget the caller asked for is one for thoughts.
    assert [payload.get("thinking_budget_tokens") for payload in payloads] == [2000, None, 2000]


def test_a_thought_it_goes_on_with_does_not_count_against_its_room():
    begun = cut_thought.CutThought("x" * 12_000, 4_000, 1_000, prompt_tokens = 2_500, window = 4_096)
    assert begun.ask_for_notes({}, [])["max_tokens"] == cut_thought.NOTES_TOKENS


@pytest.mark.parametrize("path, cap, requests", [("loop", 2000, 1), ("plain", 4000, 3)])
def test_the_callers_output_limit_still_ends_it(ask, path, cap, requests):
    streams = [*_cut("one", 220, 2000 if cap == 2000 else 2500), *_cut("two", 220, 1491), _ANSWER]
    payloads, events, _ = ask(path, streams, max_tokens = cap)
    assert len(payloads) == requests and events[-1]["finish_reason"] == "length"
    assert events[-1]["usage"]["completion_tokens"] <= cap


@pytest.mark.parametrize(
    "path, resumes",
    [("loop", True), ("final", True), ("plain", True), ("loop", False), ("final", False)],
)
def test_a_limit_above_the_window_is_kept_over_all_parts(monkeypatch, ask, path, resumes):
    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_resumes_thoughts", resumes)
    streams = [_told(f"p{n}", tokens)[1] for n, tokens in enumerate((3000, 2000))]
    payloads, events, _ = ask(path, [*streams, _ANSWER], max_tokens = 5000)
    assert [payload["max_tokens"] for payload in payloads] == [5000, 2000]
    assert events[-1]["finish_reason"] == "length"


@pytest.mark.parametrize("path", ["final", "plain"])
@pytest.mark.parametrize("begun", [_cut("one"), [_told("p0")[1]]], ids = ["thought", "answer"])
def test_a_refused_request_leaves_the_reply_as_it_was(ask, path, begun):
    _, events, _ = ask(path, [*begun, _Refused()])
    assert (_thought("one") if len(begun) == 2 else _told("p0")[0]) in "".join(
        event if isinstance(event, str) else event.get("text") or "" for event in events
    )
    assert events[-1]["finish_reason"] == "length"


@pytest.mark.parametrize("path", ["final", "plain"])
def test_a_corrupted_request_is_the_one_cleaned_up(monkeypatch, ask, path):
    def abort(_self, response):
        raise llama_cpp.LlamaStreamError(str(response.chunks is broken))

    monkeypatch.setattr(llama_cpp.LlamaCppBackend, "_abort_degenerate_stream", abort)
    broken = [_sse({"content": "@" * 4000}), _finish("stop"), _done()]
    with pytest.raises(llama_cpp.LlamaStreamError, match = "True"):
        ask(path, [_told("p0")[1], broken])


@pytest.mark.parametrize("stop", ["stop", "length"])
def test_a_reply_that_does_not_go_on_is_passed_on_as_it_came(stop):
    lines = [
        *(_sse({"reasoning_content": f"step {n} "}) for n in range(3)),
        *(_sse({"content": f"word {n} "}) for n in range(3)),
        *(_finish(stop), _usage(9), _done()),
    ]
    whole, asked = "".join(lines), []
    for size in (1, 7, 200, len(whole)):
        pieces = [whole[at : at + size] for at in range(0, len(whole), size)]
        assert "".join(cut_thought.read_on(pieces, lambda *reply: asked.append(reply))) == whole
    said = ("step 0 step 1 step 2 ", "word 0 word 1 word 2 ")
    assert [reply[:2] for reply in asked] == ([said] * 4 if stop == "length" else [])


@_SAVED
@pytest.mark.parametrize(
    "path, thinks", [("loop", False), ("final", False), ("plain", False), ("plain", True)]
)
def test_an_answer_longer_than_the_window_is_finished(ask, path, thinks, thread):
    told = [_told(f"p{n}", stop = "length" if n < 6 else "stop") for n in range(7)]
    streams = [*(_cut("one") if thinks else []), *(stream for _, stream in told)]
    payloads, events, text = ask(path, streams, thread_id = thread)
    whole = "".join(text for text, _ in told)
    assert _count([{"content": whole}]) > 3 * 4096
    assert text.removeprefix(f"<think>{_thought('one')}</think>") == whole
    for payload, (part, _) in zip(payloads[2 * thinks + 1 :], told):
        last = payload["messages"][-1]
        assert payload["continue_final_message"] is True and last["role"] == "assistant"
        assert last["content"].startswith("In part p0, line 0")
        assert last["content"].endswith(part[-1000:])
        assert _count(payload["messages"], None, payload.get("tools")) <= 4096 - 256
    assert events[-1]["finish_reason"] == "stop"
    spent = 7 * 2500 + thinks * (len(_thought("one")) // 4 + 9)
    assert events[-1]["usage"]["completion_tokens"] == spent


@_SAVED
@pytest.mark.parametrize("parts", [1, 3], ids = ["it fits", "over several windows"])
@pytest.mark.parametrize("whole", [True, False], ids = ["whole call", "cut call"])
def test_a_run_goes_on_after_a_long_answer_that_ends_in_a_call(ask, whole, parts, thread):
    said = _sse({"content": "\nNow I save it."})
    if whole:
        calls = [said, *_call(1)[1:]]
    else:
        text = '{"command":"cat > a.txt <<EOF\\n' + "one more row\\n" * 200
        call = {"index": 0, "id": "c1", "type": "function"}
        call["function"] = {"name": "terminal", "arguments": text}
        calls = [said, _sse({"tool_calls": [call]}), _finish("length"), _usage(1500), _done()]
    streams = [*(_told(f"p{n}")[1] for n in range(parts)), calls, _ANSWER]
    payloads, events, _ = ask("loop", streams, thread_id = thread)
    own, result = payloads[-1]["messages"][-2:]
    assert _count(payloads[-1]["messages"], None, payloads[-1]["tools"]) < 4096 * 3 // 4
    assert result["role"] == "tool" and "Not enough context" not in result["content"]
    assert ("No such file" in result["content"]) is whole
    assert own["content"].endswith("line 249 of the story.\n\nNow I save it.")
    # Where there is room the answer stays as it was.
    assert own["content"].startswith("In part p0, line 0" if parts == 1 else "[… omitted …]")
    assert events[-1]["finish_reason"] == "stop"


def test_a_request_that_adds_nothing_ends_the_answer(ask):
    """Some models write only markup a reader never sees once the answer is complete."""
    text, told = _told("p0")
    silent = [_sse({"content": ""}), _finish("length"), _usage(260), _done()]
    payloads, events, shown = ask("plain", [told, silent])
    assert len(payloads) == 2 and shown == text and events[-1]["finish_reason"] == "stop"
    assert events[-1]["usage"]["completion_tokens"] == 2500 + 260


def test_without_tools_an_answer_without_end_stops(ask):
    payloads, events, _ = ask("plain", [_told(f"p{n}", 3000)[1] for n in range(40)])
    assert events[-1]["finish_reason"] == "length"
    assert len(payloads) == 1 + -(-llama_cpp._CUT_REPLY_TOKENS // 3000)


def test_the_thought_the_user_continues_is_part_of_it(ask):
    begun = _thought("begun", 60)
    messages = [_QUESTION, {"role": "assistant", "content": "", "reasoning_content": begun}]
    (_, asked, second), _, text = ask(
        "plain", [*_cut("one"), _ANSWER], messages = messages, continue_final_message = True
    )
    assert [message["role"] for message in asked["messages"]] == ["user", "assistant"]
    own = asked["messages"][-1]["reasoning_content"]
    assert len(own) > len(_thought("one")) and (begun + _thought("one")).strip().endswith(own)
    assert [message["role"] for message in second["messages"]] == ["user", "assistant", "user"]
    _goes_on(second, "one")
    assert text == f"<think>{_thought('one')}</think>Finished."


def test_a_call_gives_the_next_thought_its_full_measure(ask):
    streams = [*_cuts(8, 3500), _call(1), *_cuts(8, 3500), _ANSWER]
    payloads, _, text = ask("loop", streams)
    assert text.endswith("Finished.") and len(payloads) == 34
    assert not any("thinking_budget_tokens" in payload for payload in payloads)


def test_cut_thoughts_leave_the_calls_the_user_allows(monkeypatch, ask):
    ran = []
    monkeypatch.setattr(tools, "execute_tool", lambda _name, call, **_: ran.append(call) or "ok")
    ask("loop", [*_cuts(9), _call(1), _ANSWER], max_tool_iterations = 1)
    assert ran == [{"command": "cat 1"}]


@pytest.mark.parametrize("window, goes", [(4096, True), (32768, False)], ids = ["full", "room"])
def test_its_last_part_goes_first_once_the_model_went_on(monkeypatch, ask, window, goes):
    """Else the prompt stays full for the rest of the run, and no result has room."""
    result = "\n".join(f"line {n} of the listing" for n in range(60))
    room = []

    def run(*_, result_budget_tokens, **_kwargs):
        room.append(result_budget_tokens)
        return result

    monkeypatch.setattr(tools, "execute_tool", run)
    question = {"role": "user", "content": "Write words.py. " + _thought("the task", 125)}
    streams = [*_cut("one", 230), _call(1), _ANSWER]
    payloads, _, _ = ask("loop", streams, window, thread_id = "t", messages = [question])
    went_on, after = payloads[2]["messages"], payloads[3]["messages"]
    _goes_on(payloads[2], "one", 230)
    if goes:
        went_on[-2] = {"role": "assistant", "content": "In part one seven is the step."}
    *before, turn, shown = after
    assert before == went_on and turn["reasoning_content"] == "The file has to be read."
    assert shown["content"].startswith(result[:600]) and room[0] > 1000


@_SAVED
def test_the_prompt_only_grows_until_it_is_over_the_line(monkeypatch, ask, thread):
    monkeypatch.setattr(tools, "execute_tool", lambda _name, call, **_: f"{call['command']} " * 400)
    streams = [*_cut("one", 460), *map(_call, range(7)), _ANSWER]
    payloads, _, _ = ask("loop", streams, 8192, thread_id = thread)
    rewritten = 0
    for before, after in zip(payloads[2:], payloads[3:]):
        assert before["tools"] == after["tools"] and before["messages"][0] == after["messages"][0]
        if after["messages"][: len(before["messages"])] != before["messages"]:
            rewritten += 1
            whole = [*before["messages"], *after["messages"][-2:]]
            assert _count(whole, None, after["tools"]) > 4096
    assert 0 < rewritten < 4


@_SAVED
def test_a_later_cut_thought_goes_on_in_a_prompt_that_was_full(monkeypatch, ask, thread):
    result = "\n".join(f"line {n} of the listing" for n in range(60))
    monkeypatch.setattr(tools, "execute_tool", lambda *_a, **_k: result)
    question = {"role": "user", "content": "Write words.py. " + _thought("the task", 125)}
    streams = [*_cut("one", 230)]
    for n in range(3):
        streams += [_call(2 * n), _call(2 * n + 1), *_cut(f"p{n}", 90)]
    requests = len(streams) + 1
    payloads, events, _ = ask("loop", [*streams, _ANSWER], thread_id = thread, messages = [question])
    replies, asked = _replies(payloads)
    assert len(asked) == 4 and len(payloads) == requests
    assert events[-1]["finish_reason"] == "stop"
    for payload in replies:
        # A quarter of the window is left for the thought and the answer.
        assert _count(payload["messages"], None, payload["tools"]) <= 3072 + 64
        assert payload["messages"][0]["content"].startswith("Write words.py.")
    for n in range(3):
        noted = f"In part p{n} seven"
        _goes_on(next(p for p in replies if noted in json.dumps(p["messages"])), f"p{n}", 90)


def test_a_recall_leaves_the_room_and_the_archive_holds_no_request_of_studio(monkeypatch, ask):
    archived, budgets = [], []
    answers = {"enabled": True, "can_archive": True, "reachable": True, "note_branch": None}
    for name, answer in answers.items():
        monkeypatch.setattr(conversation_archive, name, lambda *_a, answer = answer, **_k: answer)
    monkeypatch.setattr(
        conversation_archive, "archive_turns", lambda _id, gone, **_k: archived.extend(gone) or 1
    )
    monkeypatch.setattr(compaction_transcript, "write", lambda *_a, **_k: None)

    def recall(messages, _thread, *, budget_tokens, **_):
        budgets.append((_count(messages), budget_tokens))

    monkeypatch.setattr(llama_cpp, "_search_recall", recall)
    monkeypatch.setattr(tools, "execute_tool", lambda _name, call, **_: f"{call['command']} " * 400)
    turns = [
        {"role": "user", "content": "And this?"},
        {"role": "assistant", "content": "so " * 480},
    ]
    streams = [*_cuts(2, 700), *map(_call, range(5)), *_cuts(2, 700), _call(9), _ANSWER]
    ask("loop", streams, thread_id = "t", messages = [*turns * 6, _QUESTION])
    # Right after two replies of 700 tokens the recall leaves room for as much again.
    assert all(4096 - used - room > 1400 for used, room in (budgets[0], budgets[-1]))
    assert archived and not any(map(context_window.goes_on_from_notes, archived))


@pytest.mark.parametrize("window", [4096, 131072])
def test_room_for_a_reply_changes_only_after_a_cut(window):
    room = cut_thought.ReplyRoom(window)
    room.replied(window)
    assert room.tokens == window // 4 and room.percent(None) is None and room.percent(85) == 85
    room.replied(9, cut = True)
    # A reply as long as the last but one has to fit too.
    assert room.tokens == window // 2
    room.replied(window // 3, cut = True)
    assert room.tokens == window // 2 and room.percent(None) == room.percent(85) == 50
    assert room.percent(40) == 40
    room.replied(100)
    room.replied(100)
    assert room.tokens == window // 4 and room.percent(None) is None


def test_the_newest_exchange_alone_over_the_line_still_drops_the_older_ones():
    from core.inference.checkpoint import fit_checkpoint_context
    from core.inference.turn_record import TurnRecord

    messages = [dict(_QUESTION)]
    for n, size in enumerate((1200, 1200, 12400)):
        function = {"name": "terminal", "arguments": json.dumps({"command": f"step {n}"})}
        call = {"id": f"c{n}", "type": "function", "function": function}
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{n}", "name": "terminal", "content": "x" * size},
        ]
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
    # The record still names them.
    assert "step 0" in json.dumps(fitted)


def test_the_notes_stay_with_what_followed_them_and_are_no_users_turn():
    from core.inference import checkpoint, instruction_pin
    from core.inference.turn_record import _exchanges

    def step(n):
        function = {"name": "terminal", "arguments": json.dumps({"command": f"step {n}"})}
        call = {"id": f"c{n}", "type": "function", "function": function}
        return [
            {"role": "assistant", "content": f"I do {n}.", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{n}", "name": "terminal", "content": f"done {n}"},
        ]

    go_on = {"role": "user", "content": llama_cpp._continue_after_length_message()}
    notes = [{"role": "assistant", "content": "Seven is the step."}, go_on]
    messages = [_QUESTION, *step(0), *notes, *step(1), *step(2), *step(3)]
    kept, _ = context_window.truncate_oldest_messages(messages, 0.0)
    assert kept == [_QUESTION, *notes, *step(3)]
    assert checkpoint._live_turn_groups(messages) == [step(0), [*notes, *step(1)], step(2)]
    assert not instruction_pin.is_substantive(go_on)
    assert [found.note for found in _exchanges(messages)][:2] == [
        "I do 0.",
        "Seven is the step.\n\nI do 1.",
    ]


def test_the_speed_of_a_reply_read_on_covers_all_its_parts():
    def part(finish, tokens, step_ms):
        timings = {
            "predicted_n": tokens,
            "predicted_ms": (tokens - 1) * step_ms,
            "predicted_per_second": 1000.0 / step_ms,
        }
        choice = {"index": 0, "delta": {"reasoning_content": "Hm"}, "finish_reason": finish}
        event = {"choices": [choice], "timings": timings, "usage": {"completion_tokens": tokens}}
        return ["data: " + json.dumps(event) + "\n"]

    parts = [(part("stop", 11, 40.0), 0)]
    lines = "".join(
        cut_thought.read_on(
            part("length", 11, 10.0), lambda *_reply: parts.pop() if parts else None
        )
    ).splitlines()
    timings = [cut_thought.stream_event(line).get("timings") for line in lines]
    last = [t for t in timings if t][-1]
    assert (last["predicted_n"], last["predicted_ms"]) == (22, 500.0)
    assert last["predicted_per_second"] == pytest.approx(40.0)
    assert last["predicted_per_token_ms"] == pytest.approx(25.0)
