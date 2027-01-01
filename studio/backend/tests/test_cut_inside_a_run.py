# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool run that was compacted while it worked: the next message goes on from its last prompt."""

import asyncio
import collections
import json
import threading
from pathlib import Path

import pytest
import test_llama_cpp_tool_loop as loop

from core.inference import cloud_compaction, cut_thought, llama_cpp, tools, turn_record
from core.inference.context_window import (
    counted_without_thoughts,
    local_fit_limits,
    prompt_ceiling,
)
from core.rag import config as rag_config

CHAT = "run"
WINDOW = 8192
CALLS = 40
TOOLS = [
    {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
    for name in ("terminal", "search_conversation")
]
# Each shows a thought; the second only those after the last user message.
KEEPS = "{% for m in messages %}[{{ m.role }}]{{ m.reasoning_content or '' }}{{ m.content }}{% endfor %}"
STRIPS = (
    "{% set last = messages | map(attribute='role') | list %}"
    "{% set ns = namespace(at=0) %}{% for r in last %}{% if r == 'user' %}{% set ns.at = loop.index0 %}"
    "{% endif %}{% endfor %}{% for m in messages %}[{{ m.role }}]{% if loop.index0 > ns.at %}"
    "{{ m.reasoning_content or '' }}{% endif %}{{ m.content }}{% endfor %}"
)


SWITCH = (
    "{% if preserve_thinking is not defined or preserve_thinking %}"
    + KEEPS
    + "{% else %}"
    + STRIPS
    + "{% endif %}"
)


COMPACTED = "[Compacted to save room"


def _text(text):
    return [{"type": "text", "text": text}]


def _tokens(messages, *_a, **_kw):
    return sum(
        8 + (len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or ""))) // 3
        for m in messages
    )


def _plain(message):
    """What a template renders: the client writes null for no text, and spaces into the arguments."""
    calls = [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for call in message.get("tool_calls") or ()
    ]
    return message["role"], message.get("content") or "", calls


class Chat:
    def __init__(
        self,
        monkeypatch,
        saved = True,
        template = KEEPS,
        thought = "",
        ids = "call-{}",
        reserve = 0,
    ):
        monkeypatch.setattr(rag_config, "CONVERSATION_RECALL_RESERVE_TOKENS", reserve)
        monkeypatch.setattr(llama_cpp, "_STICKY_RECALL", collections.OrderedDict())
        monkeypatch.setattr(llama_cpp, "_LIVE_TOOL_TURNS", collections.OrderedDict())
        monkeypatch.setattr(turn_record, "_SENT", collections.OrderedDict())
        monkeypatch.setattr(llama_cpp, "_backend_supports_tools", lambda *_a: True)
        monkeypatch.setattr(
            "core.inference.tools.execute_tool",
            lambda name, arguments, **_kw: tools._ask_user_result(arguments)
            if name == "ask_user"
            else self.output(arguments["command"]),
        )
        self.streams, self.payloads = [], []
        self.backend = loop._make_backend(monkeypatch, self.streams, self.payloads)
        self.backend._effective_context_length = WINDOW
        self.backend._chat_template = template
        self.thought, self.ids = thought, ids
        monkeypatch.setattr(self.backend, "count_chat_tokens", _tokens)
        self.saved, self.history, self.rows = saved, [], 0
        if saved:
            from storage import studio_db
            studio_db.upsert_chat_thread(
                {"id": CHAT, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}
            )

    @staticmethod
    def output(command):
        return f"output of {command}\n" + f"{command} line\n" * 40

    def _save(
        self,
        role,
        content,
        truncation = None,
    ):
        if not self.saved:
            return
        from storage import studio_db

        studio_db.upsert_chat_message(
            {
                "id": f"{CHAT}-{self.rows}",
                "threadId": CHAT,
                "role": role,
                "content": content,
                "createdAt": self.rows + 2,
                "parentId": f"{CHAT}-{self.rows - 1}" if self.rows else None,
                "metadata": {"custom": {"contextTruncation": truncation}} if truncation else {},
            }
        )
        self.rows += 1

    def say_without_tools(self, text):
        self.streams[:] = [[loop._sse({"content": "Done."}), loop._finish("stop"), loop._done()]]
        list(
            self.backend.generate_chat_completion(
                messages = [*self.history, {"role": "user", "content": text}],
                context_overflow = "truncate_oldest",
                max_tokens = WINDOW,
                **({"thread_id": CHAT} if self.saved else {}),
            )
        )
        return list(map(_plain, self.payloads[-1]["messages"]))

    def say(
        self,
        text,
        calls = 0,
        notice_at = None,
        stop_after = None,
        tools = None,
        ends_with = None,
        **asked,
    ):
        """One message; returns the prompts sent for it and the merged report the page saves."""
        self._save("user", _text(text))
        self.history.append({"role": "user", "content": text})
        first = len(self.payloads)
        commands = [f"step {first}-{index}" for index in range(calls)]
        self.streams[:] = [
            [
                loop._sse({"reasoning_content": self.thought}) if self.thought else "",
                loop._tool_call_sse("terminal", {"command": command}, self.ids.format(command)),
                loop._finish("tool_calls"),
                loop._done(),
            ]
            for command in commands
        ]
        if notice_at is not None:
            plan = "I will now read the next file with the terminal."
            self.streams.insert(
                notice_at, [loop._sse({"content": plan}), loop._finish("stop"), loop._done()]
            )
        if ends_with:
            self.streams.append(loop._structured_tool_call("ask_user", ends_with, f"ask-{first}"))
        else:
            self.streams.append(
                [loop._sse({"content": "Done."}), loop._finish("stop"), loop._done()]
            )
        report, started, cards = {}, {}, []
        for event in self.backend.generate_chat_completion_with_tools(
            messages = [dict(message) for message in self.history],
            tools = TOOLS if tools is None else tools,
            max_tool_iterations = 999,
            context_overflow = "truncate_oldest",
            max_tokens = WINDOW,
            nudge_tool_calls = True,
            **asked,
            **({"thread_id": CHAT} if self.saved else {}),
        ):
            if event.get("type") == "context_truncated":
                report.update(event)
            if event.get("type") == "tool_start":
                started[event["tool_call_id"]] = event.get("arguments") or {}
            if event.get("type") == "tool_end":
                # Studio's own look-up is a card too, and the page sends it back like any other.
                call_id = event["tool_call_id"]
                cards.append((call_id, event["tool_name"], started[call_id], event["result"]))
            if stop_after and len(cards) >= stop_after:
                break
        parts = []
        for call_id, name, arguments, result in cards:
            function = {"name": name, "arguments": json.dumps(arguments)}
            thought = {"reasoning_content": self.thought} if self.thought else {}
            self.history += [
                {
                    "role": "assistant",
                    "content": None,
                    **(thought if name == "terminal" else {}),
                    "tool_calls": [{"id": call_id, "type": "function", "function": function}],
                },
                {"role": "tool", "tool_call_id": call_id, "name": name, "content": result},
            ]
            parts.append(
                {
                    "type": "tool-call",
                    "toolCallId": call_id,
                    "toolName": name,
                    "args": arguments,
                    "argsText": function["arguments"],
                    "result": result,
                }
            )
        if not stop_after and not ends_with:
            self.history.append({"role": "assistant", "content": "Done."})
            parts += _text("Done.")
        self._save("assistant", parts, report or None)
        return [list(map(_plain, sent["messages"])) for sent in self.payloads[first:]], report


@pytest.fixture
def chat(rag_conn, stub_embeddings, monkeypatch):
    return lambda **options: Chat(monkeypatch, **options)


def _results(prompt):
    return [text for role, text, _ in prompt if role == "tool"]


def _own(prompt):
    """Without what Studio looked up by itself."""
    searched = [any(name == "search_conversation" for name, _ in calls) for _, _, calls in prompt]
    return [row for row, *of in zip(prompt, searched, [False, *searched]) if not any(of)]


@pytest.mark.parametrize("saved, notice_at", [(True, None), (True, 30), (True, 38), (False, None)])
def test_the_next_message_goes_on_from_the_prompt_of_the_run(chat, saved, notice_at):
    chat = chat(saved = saved)
    sent, report = chat.say("Read all files.", calls = CALLS, notice_at = notice_at)
    assert report["dropped_messages"] and len(_results(sent[-1])) < CALLS

    for text in ("Make a commit.", "Thanks."):
        before = [*sent[-1], ("assistant", "Done.", [])]
        sent, report = chat.say(text)
        assert _own(sent[0]) == [*_own(before), ("user", text, [])]
        assert not report.get("checkpoint_started")


@pytest.mark.parametrize("saved", [True, False])
def test_a_message_without_tools_goes_on_from_it_too(chat, saved):
    chat = chat(saved = saved)
    sent, _ = chat.say("Read all files.", calls = CALLS)
    *before, (role, text, _) = chat.say_without_tools("Thanks.")
    assert before == [*sent[-1], ("assistant", "Done.", [])]
    assert role == "user" and text.endswith("Thanks.")


@pytest.mark.parametrize("refused", [False, True])
def test_the_open_steps_of_the_plan_stay_when_its_call_goes(chat, refused):
    steps = [
        {"step": f"Step {index}", "status": "completed" if index < 2 else "pending"}
        for index in range(5)
    ]
    call = {
        "id": "p",
        "type": "function",
        "function": {"name": "update_todos", "arguments": json.dumps({"todos": steps})},
    }
    made = lambda index: [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{index}",
                    "function": {"name": "terminal", "arguments": f'{{"command": "cat {index}"}}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": f"c{index}",
            "content": f"file {index}\n" + "a line of it\n" * 60,
        },
    ]
    asked = {"role": "user", "content": "Read all files."}
    plan = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "p", "content": "Task list updated: 2 of 5 done."},
    ]
    if refused:
        wrong = {**call, "id": "q", "function": {"name": "update_todos", "arguments": "{}"}}
        plan += [
            {"role": "assistant", "content": "", "tool_calls": [wrong]},
            {"role": "tool", "tool_call_id": "q", "content": "Error: todos must be a list."},
        ]
    run = [asked, *plan, *(row for index in range(40) for row in made(index))]
    record = turn_record.TurnRecord(lambda: run)
    fitted, _ = llama_cpp._fit_context(
        run,
        context_length = WINDOW,
        max_tokens = WINDOW,
        count_tokens = _tokens,
        can_reset = True,
        turn_record = record,
        checkpoint_source = [asked],
    )
    shown = [m["tool_calls"][0]["function"] for m in fitted if m.get("tool_calls")]
    assert json.loads(shown[0]["arguments"])["todos"] == steps and shown[-1]["arguments"].endswith(
        '39"}'
    )
    assert _tokens(fitted) <= WINDOW * 3 // 4


def test_calls_from_before_the_run_change_nothing(chat):
    chat = chat()
    chat.say("Look at one file.", calls = 2)
    sent, report = chat.say("Read all files.", calls = CALLS)
    assert report["checkpoint_started"]
    for text in ("Make a commit.", "Thanks."):
        before = [*sent[-1], ("assistant", "Done.", [])]
        sent, report = chat.say(text)
        assert _own(sent[0]) == [*_own(before), ("user", text, [])]
        assert not report["checkpoint_started"]


@pytest.mark.parametrize("saved", [True, False])
def test_a_model_that_gives_every_call_the_same_id(chat, saved):
    chat = chat(saved = saved, ids = "call_0")
    sent, _ = chat.say("Read all files.", calls = CALLS)
    for text, calls in (("Make a commit.", 0), ("Look at one more.", 1), ("Thanks.", 0)):
        before = [*sent[-1], ("assistant", "Done.", [])]
        sent, report = chat.say(text, calls = calls)
        assert _own(sent[0]) == [*_own(before), ("user", text, [])]
        assert not report["checkpoint_started"]


def test_one_call_made_twice_under_one_id_compacts_as_before():
    call = {"id": "call_0", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}}
    made = [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "content": "a"},
    ]
    other = {**call, "function": {**call["function"], "arguments": "{}"}}
    done = {"role": "assistant", "content": "Done."}
    assert turn_record.rows_after_cut([*made, done], call) == [done]
    assert turn_record.rows_after_cut([*made, {**made[0], "tool_calls": [other]}, done], call)[
        1:
    ] == [done]
    assert turn_record.rows_after_cut([*made, *made, done], call) is None


@pytest.mark.parametrize("again", ["Make a commit.", "Something else."])
def test_an_answer_made_again_and_a_branch_go_on_from_the_run(chat, again):
    chat = chat()
    sent, _ = chat.say("Read all files.", calls = CALLS)
    before = [*sent[-1], ("assistant", "Done.", [])]
    history, rows = list(chat.history), chat.rows
    chat.say("Make a commit.")
    chat.history, chat.rows = history, rows
    sent, report = chat.say(again)
    assert _own(sent[0]) == [*before, ("user", again, [])]
    assert not report["checkpoint_started"]


def test_a_stopped_run_keeps_its_results_too(chat):
    chat = chat()
    sent, _ = chat.say("Read all files.", calls = CALLS, stop_after = 34)
    before = sent[-1]
    sent, report = chat.say("Make a commit.")
    assert sent[0][: len(before)] == before
    assert not report["checkpoint_started"]


@pytest.mark.parametrize(
    "template, thought, goes_on", [(STRIPS, "", True), (STRIPS, "Hm.", False), (KEEPS, "Hm.", True)]
)
def test_only_where_the_server_finds_the_run_in_its_cache(chat, template, thought, goes_on):
    chat = chat(template = template, thought = thought)
    chat.say("Read all files.", calls = CALLS)
    _, report = chat.say("Make a commit.")
    assert report["checkpoint_started"] is not goes_on


@pytest.mark.parametrize("calls", [33, 36])
def test_the_run_never_leaves_only_its_thoughts(chat, monkeypatch, calls):
    """That would free little, and the server would read all the rest again."""
    chat = chat(thought = "I should read the next file now. " * 8, template = SWITCH)
    chat.backend._supports_preserve_thinking = chat.backend._preserve_thinking_default = True

    def tokens(messages, *_a, **_kw):
        asked = max((i for i, m in enumerate(messages) if m["role"] == "user"), default = 0)
        shown = messages[asked if counted_without_thoughts.get() else 0 :]
        return _tokens(messages) + sum(len(m.get("reasoning_content") or "") // 3 for m in shown)

    monkeypatch.setattr(chat.backend, "count_chat_tokens", tokens)
    chat.say("Read all files.", calls = calls)

    def thoughtless(payload):
        calls = [m for m in payload["messages"] if m.get("tool_calls")]
        ids = {m["tool_calls"][0]["id"] for m in calls if not m.get("reasoning_content")}
        return {i for i in ids if not i.startswith("conv_recall_")}

    as_sent = thoughtless(chat.payloads[-1])
    for index in range(9):
        first = len(chat.payloads)
        _, report = chat.say(f"Look at file {index}.", calls = 2)
        for payload in chat.payloads[first:]:
            assert thoughtless(payload) == as_sent or not as_sent & thoughtless(payload)
        if report["checkpoint_started"]:
            break
    assert report["checkpoint_started"]


@pytest.mark.parametrize("fits", [True, False])
def test_a_message_that_compacts_in_its_middle_is_read_once(chat, fits):
    chat = chat()
    if fits:
        # The first run fits the window, the second message goes over the line.
        chat.say("Read a few files.", calls = 14)
    else:
        chat.say("Read all files.", calls = CALLS)
    for index in range(20):
        sent, report = chat.say(f"Look at part {index}.", calls = 3)
        if report.get("checkpoint_started"):
            break
    assert len(sent[0]) > len(sent[-1])
    saved = report["boundary_messages"], report["boundary_exchanges"]
    for text in ("Make a commit.", "Thanks."):
        # Byte for byte: the page writes the same calls in another way.
        before, first = chat.payloads[-1]["messages"], len(chat.payloads)
        _, report = chat.say(text)
        assert chat.payloads[first]["messages"][: len(before)] == before
        assert (report["boundary_messages"], report["boundary_exchanges"]) == saved
    turn_record._SENT.clear()
    llama_cpp._LIVE_TOOL_TURNS.clear()
    for again in (True, False):
        assert chat.say("One more.")[1]["checkpoint_started"] == again


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("template, thought", [(KEEPS, ""), (STRIPS, "I read on. ")])
@pytest.mark.parametrize("calls", [0, 9])
def test_a_run_that_fitted_is_cut_as_inside_it(chat, saved, template, thought, calls):
    chat = chat(saved = saved, template = template, thought = thought)
    _, report = chat.say("Read all files.", calls = 23 if not calls else 20)
    assert not report
    sent, report = chat.say("Make a commit. " + "x " * 800 * (not calls), calls = calls)
    assert report["dropped_messages"]
    kept = _results(_own(sent[-1]))
    assert kept[0].startswith(COMPACTED) and "step 0-19 line" in "".join(kept) and len(kept) > 8
    for text in ("Thanks.", "Bye."):
        before = _own(sent[-1])
        sent, report = chat.say(text)
        assert _own(sent[0])[: len(before)] == before and not report.get("checkpoint_started")


@pytest.mark.parametrize("told_by", ["the question", "the answer of the run"])
def test_the_record_quotes_what_was_asked_since(chat, monkeypatch, told_by):
    monkeypatch.setitem(globals(), "WINDOW", 4 * WINDOW)
    chat = chat(saved = False)
    wings = [
        f"{a}{b}{c}{d}" for a in "bdfgk" for b in "aeiou" for c in "lrstv" for d in ("dor", "min")
    ]
    rows = [
        f"The relay of the {wing} wing listens on port {4000 + i}." for i, wing in enumerate(wings)
    ]

    def output(command):
        at = int(command.split("-")[1])
        return "\n".join([command, *rows[at::88], "x" * 500, "end"])

    chat.output = output
    chat.say("Read all files.", calls = 88)
    asked = f"Which port does the relay of the {wings[9]} wing listen on? "
    if told_by != "the question":
        chat.history[-1]["content"], asked = f"Left to do: the {wings[9]} wing.", "Go on. "
    sent, report = chat.say(asked + "x " * 6000)
    assert report["dropped_messages"] and rows[9] in _results(sent[0])[0]


def test_a_finished_run_leaves_little_to_read_in_a_large_window(chat, monkeypatch):
    monkeypatch.setitem(globals(), "WINDOW", 8 * WINDOW)
    chat = chat()
    chat.say("Read all files.", calls = 180)
    sent, report = chat.say("Make a commit. " + "x " * 9000)
    assert report["checkpoint_started"] and _results(_own(sent[0]))[0].startswith(COMPACTED)
    assert 0 < report["prompt_tokens_after"] - 18000 // 3 - turn_record._RUN_TOKENS < 4096


def test_a_run_that_still_fits_is_counted_once(chat, monkeypatch):
    chat = chat(saved = False)
    chat.say("Read all files.", calls = 15)
    counted = []
    monkeypatch.setattr(
        chat.backend, "count_chat_tokens", lambda *a, **k: counted.append(1) or _tokens(*a)
    )
    _, report = chat.say("Thanks.")
    assert not report and len(counted) == 1


@pytest.mark.parametrize("saved", [True, False])
def test_a_run_too_large_to_keep_is_not_brought_back(chat, saved):
    chat = chat(saved = saved)
    chat.output = lambda command: f"{command} line\n" * 480
    chat.say("Read all files.", calls = 2)
    sent, report = chat.say("Make a commit. " + "x " * 3000)
    assert report["dropped_messages"] and not turn_record._SENT
    before = _own(sent[-1])
    assert _own(chat.say("Thanks.")[0][0])[: len(before)] == before


def test_a_run_whose_calls_share_one_id_is_dropped_once(chat):
    chat = chat(ids = "call_0")
    chat.say("Read all files.", calls = 23)
    sent, report = chat.say("Make a commit. " + "x " * 800)
    assert report["checkpoint_started"]
    before = _own(sent[-1])
    sent, report = chat.say("Thanks.")
    assert _own(sent[0])[: len(before)] == before and not report["checkpoint_started"]


@pytest.mark.parametrize("finished", [True, False])
def test_a_record_names_every_file_that_the_request_changed(finished):
    def exchange(
        at,
        name,
        path,
        note,
        result = "Edited.",
    ):
        call = {"id": f"c{at}", "function": {"name": name, "arguments": json.dumps({"path": path})}}
        return [
            {"role": "assistant", "content": note, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{at}", "name": name, "content": result},
        ]

    rows = [
        *exchange(0, "edit_file", "a.py", "a.py rounds twice."),
        *exchange(1, "read_file", "b.py", "Now b.py."),
        *exchange(2, "edit_file", "c.py", "c.py drops the last row."),
        *exchange(3, "edit_file", "a.py", "It also needs an import."),
        *exchange(4, "edit_file", "b.py", "b.py too.", "Error: no such text."),
        *exchange(5, "read_file", "d.py", "Now d.py."),
        *exchange(6, "edit_file", "d.py", "d.py leaks."),
    ]
    exchanges = turn_record._exchanges(rows)
    notes = turn_record._Notes(exchanges[:-1], exchanges[-1:], False, finished = finished)
    notes.name_changes(1000)
    listed = [
        "a.py: a.py rounds twice. It also needs an import.",
        "c.py: c.py drops the last row.",
        "d.py: d.py leaks.",
    ]
    assert notes.changed == listed
    text = notes.texts(notes.listed(1000))[0]
    head = "Every file that this request changed" + " until this list was made" * (not finished)
    assert "\n".join([head + ":", *(f"- {line}" for line in listed)]) in text
    notes.name_changes(21)
    assert notes.changed == ["a.py", "c.py", "d.py"]
    notes.name_changes(20)
    assert notes.changed == ["(1 more, changed before these)", "c.py", "d.py"]


def test_a_page_read_between_the_edits_hides_none_of_them():
    rows = []
    for at, (name, arguments) in enumerate(
        [
            ("web_search", {"url": "https://example.com/a"}),
            ("edit_file", {"path": "a.py"}),
            ("web_search", {"url": "https://example.com/a"}),
            ("edit_file", {"path": "b.py"}),
            ("web_search", {"url": "https://example.com/a"}),
        ]
    ):
        call = {"id": f"c{at}", "function": {"name": name, "arguments": json.dumps(arguments)}}
        rows += [
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": f"c{at}", "name": name, "content": f"Row {at}."},
        ]
    notes = turn_record._Notes(turn_record._exchanges(rows), [], False)
    assert notes.source_of == [2, 0, 2, 1, 2]
    notes.name_changes(1000)
    assert notes.changed == ["a.py", "b.py"]


@pytest.mark.parametrize("window", [8180, 8225, 8765])
def test_a_shorter_note_alone_does_not_have_everything_read_again(chat, monkeypatch, window):
    # At these sizes the note about the earlier turns is all that is over the line at some step.
    monkeypatch.setitem(globals(), "WINDOW", window)
    chat = chat()
    for index in range(18):
        sent, _ = chat.say(f"Look {index}", calls = 3)
        for before, after in zip(sent, sent[1:]):
            assert after[0] == before[0] or len(after) < len(before)


def _look_ups(messages):
    ids = [call["id"] for m in messages for call in m.get("tool_calls") or ()]
    return [i for i in ids if i.startswith("conv_recall_")]


@pytest.mark.parametrize("tools", [True, False])
def test_the_first_message_looks_up_what_the_run_lost(chat, tools):
    chat = chat()
    sent, _ = chat.say("Read all files.", calls = CALLS)
    lost = "step 0-3 line"
    assert lost not in str(chat.payloads[-1]["messages"])
    before = len(sent[-1]) + 1
    if not tools:
        prompt = chat.say_without_tools("What did step 0-3 print?")
        assert lost in prompt[-1][1] and len(prompt) == before + 1
        return
    sent, _ = chat.say("What did step 0-3 print?")
    question, look_up, found = sent[0][before:]
    assert question[1] == "What did step 0-3 print?" and lost in found[1]
    # As on the first message only: the next one is looked up when earlier turns match it.
    sent, _ = chat.say("Thanks.")
    assert sent[0][-1] == ("user", "Thanks.", [])


@pytest.mark.parametrize("reserve", [500, 3000])
def test_the_first_message_goes_on_only_with_room_for_the_look_up(chat, reserve):
    chat = chat(reserve = reserve)
    sent, _ = chat.say("Read all files.", calls = CALLS)
    room = WINDOW * 13 // 16 - _tokens(chat.payloads[-1]["messages"])
    assert 500 < room - 100 < 3000
    _, report = chat.say("What did step 0-3 print?")
    assert report["checkpoint_started"] == (reserve > room)
    assert _look_ups(chat.payloads[-1]["messages"])


@pytest.mark.parametrize("share, goes_on", [(0.77, True), (0.80, True), (0.83, False)])
def test_a_message_just_over_the_line_does_not_have_the_run_read_again(chat, share, goes_on):
    chat = chat(thought = "Read on. ")
    chat.say("Read all files.", calls = CALLS)
    before = _own(chat.say("Go on.")[0][-1])
    rows = [m for m in chat.payloads[-1]["messages"] if "conv_recall" not in json.dumps(m)]
    size = _tokens([*rows, {"content": "Done."}, {}])
    assert size < WINDOW * 0.7
    sent, _ = chat.say("x" * 3 * int(WINDOW * share - size))
    assert (_own(sent[0])[: len(before)] == before) == goes_on


def test_the_look_up_keeps_its_room_in_a_large_window(chat, monkeypatch):
    monkeypatch.setitem(globals(), "WINDOW", 8 * WINDOW)
    chat = chat(reserve = 2048)
    chat.say("Read all files.", calls = 8 * CALLS)
    before = chat.payloads[-1]["messages"]
    question = "What did step 0-3 print? "
    question += "x" * 3 * int(WINDOW * 0.77 - _tokens(before) - len(question))
    chat.say(question)
    sent = chat.payloads[-1]["messages"]
    assert sent[: len(before)] == before
    assert len(_look_ups(sent)) == len(_look_ups(before)) + 1
    assert WINDOW * 3 // 4 < _tokens(sent) <= WINDOW * 13 // 16


@pytest.mark.parametrize("max_tokens, kept", [(400, 400), (2048, 2048), (4000, 1536), (None, 1536)])
def test_a_reply_limit_that_had_its_whole_room_keeps_it(max_tokens, kept):
    assert WINDOW - prompt_ceiling(WINDOW, max_tokens) == kept


def test_auto_compact_at_a_high_share_keeps_the_room_of_a_reply_limit():
    limits = local_fit_limits(WINDOW, 700, 90)
    assert WINDOW - prompt_ceiling(*limits, (WINDOW, 700)) == 700


@pytest.mark.parametrize("calls", [56, 64])
def test_names_of_files_and_rules_in_the_prompt_leave_the_look_up_its_room(
    chat, monkeypatch, calls
):
    monkeypatch.setitem(globals(), "WINDOW", 2 * WINDOW)
    chat = chat(reserve = 2048)
    chat.say("See this.\n<attachment name=plan.txt>\nbody\n</attachment>")
    chat.say("Never restart the service. " + "The hall was painted in spring. " * 520)
    _, report = chat.say("Read all files.", calls = calls)
    before, first = chat.payloads[-1]["messages"], len(chat.payloads)
    assert "plan.txt" in before[0]["content"] and report["boundary_notes"]
    goes_on = WINDOW * 13 // 16 - _tokens(before) > 2100
    assert goes_on == (calls == 56)
    _, after = chat.say("What did step 2-3 print?")
    assert after["checkpoint_started"] != goes_on
    assert after["boundary_notes"] == report["boundary_notes"]
    sent = chat.payloads[first]["messages"]
    assert (sent[: len(before)] == before) == goes_on
    assert "step 2-3 line" in sent[-1]["content"] and _tokens(sent) <= WINDOW * 3 // 4


@pytest.mark.parametrize("calls", [CALLS, CALLS - 4])
def test_the_passages_studio_looked_up_stay_once_and_in_their_place(chat, calls):
    chat = chat()
    chat.say("The allotment key hangs behind the blue watering can.")
    chat.say("Give me a recipe for pea soup. " * 8)
    chat.say("Correction: the allotment key now hangs beside the compost lid.")
    sent, _ = chat.say("Read all files.", calls = calls)
    run = found = _look_ups(chat.payloads[-1]["messages"])
    assert run
    left, seen = set(), set()
    # The first is looked up, the second asks for what was said before the run.
    for text in (
        "Make a commit.",
        "Where does the allotment key hang?",
        "Thanks.",
        "Tell me again where the allotment key hangs.",
        "Bye.",
    ):
        before = [*sent[-1], ("assistant", "Done.", [])]
        sent, report = chat.say(text)
        assert not report["checkpoint_started"]
        assert _own(sent[0]) == [*_own(before), ("user", text, [])]
        now = _look_ups(chat.payloads[-1]["messages"])
        # What the run had looked up stays; of the later ones each can leave once.
        assert now[: len(run)] == run and len(set(now)) == len(now)
        assert [i for i in now if i in found] == [i for i in found if i in now]
        assert not left.intersection(now)
        left |= set(found) - set(now)
        found, seen = now, seen | set(now)
    assert seen - set(run)


@pytest.mark.parametrize("calls", [0, 5])
def test_a_look_up_leaves_only_when_little_stands_after_it(chat, monkeypatch, calls):
    monkeypatch.setitem(globals(), "WINDOW", 20480)
    chat = chat(reserve = 1024)
    chat.say("Read all files.", calls = 61)
    chat.say("What did step 0-3 print?", calls = calls)
    before, first = chat.payloads[-1]["messages"], len(chat.payloads)
    look_up = _look_ups(before)[-1]
    _, report = chat.say("Thanks.")
    assert not report["checkpoint_started"]
    after = chat.payloads[first]["messages"]
    assert (look_up in _look_ups(after)) == (calls > 0)
    if calls:
        assert after[: len(before)] == before


def stores_of_chats(monkeypatch):
    monkeypatch.setattr(cloud_compaction, "_memory_summaries", collections.OrderedDict())
    monkeypatch.setattr(cut_thought, "_pending", {})
    monkeypatch.setattr(cut_thought, "_taken", {})
    return (
        llama_cpp._STICKY_RECALL,
        llama_cpp._LIVE_TOOL_TURNS,
        turn_record._SENT,
        cloud_compaction._memory_summaries,
        cut_thought._pending,
        cut_thought._taken,
    )


@pytest.mark.parametrize(
    "way", ["deleted", "all deleted", "temporary chat ended", "account deleted"]
)
def test_memory_keeps_nothing_of_a_chat_that_is_gone(chat, monkeypatch, way):
    from routes import chat_history
    from storage import studio_db

    chat = chat()
    chat.say("The allotment key hangs behind the blue watering can.")
    chat.say("Read all files.", calls = CALLS)
    for store in (llama_cpp._LIVE_TOOL_TURNS, turn_record._SENT):
        assert [key[1] for key in store] == [CHAT]
    kept = stores_of_chats(monkeypatch)
    account = next(iter(turn_record._SENT))[0]
    for store in kept:
        store[account, CHAT] = store[account, "other"] = store["another account", CHAT] = {}

    async def no_sandboxes(*_a):
        return [], []

    monkeypatch.setattr(chat_history, "_remove_sandboxes", no_sandboxes)
    monkeypatch.setattr(chat_history, "_cancel_active_generations", lambda _ids: None)
    if way == "deleted":
        payload = chat_history.ChatDeleteRequest(ids = [CHAT])
        asyncio.run(chat_history.delete_threads(payload, None, current_subject = "me"))
    elif way == "all deleted":
        asyncio.run(chat_history.clear_history(None, current_subject = "me"))
    elif way == "temporary chat ended":
        monkeypatch.setattr(chat_history, "get_chat_thread", lambda _id: None)
        payload = chat_history.TemporaryChatsEnded(ids = [CHAT])
        assert chat_history.end_temporary_chats(payload, current_subject = "me") == {"kept": []}
    else:
        llama_cpp.forget_chats(account)
    others = {("another account", CHAT)} | (
        {(account, "other")} if way != "account deleted" else set()
    )
    assert all({key[:2] for key in store} == others for store in kept)
    if "deleted" in way and way != "account deleted":
        assert studio_db.chat_thread_deleted(CHAT)


@pytest.mark.parametrize("way", ["deleted", "temporary chat ended"])
def test_a_reply_that_ends_after_its_chat_leaves_nothing(chat, monkeypatch, way):
    from routes import chat_history
    from state.active_generations import ActiveGeneration

    chat = chat(saved = way == "deleted")
    kept = stores_of_chats(monkeypatch)
    key = llama_cpp._sticky_key(CHAT)
    monkeypatch.setattr(tools, "remove_tool_outputs", lambda _id: False)
    first, second = (ActiveGeneration(threading.Event(), thread_id = CHAT) for _ in range(2))
    with first:
        with second:
            if way == "deleted":
                chat_history._forget_prompts([CHAT])
            else:
                payload = chat_history.TemporaryChatsEnded(ids = [CHAT])
                chat_history.end_temporary_chats(payload, current_subject = "me")
            for store in kept:
                store[key] = store["another account", CHAT] = {}
        assert all(key in store for store in kept)
    assert all(list(store) == [("another account", CHAT)] for store in kept)
    with first:
        kept[0][key] = {}
    assert key in kept[0]


def test_after_a_restart_the_chat_compacts_as_before(chat):
    chat = chat()
    _, report = chat.say("Read all files.", calls = CALLS)
    assert report["boundary_messages"] == 0
    _, report = chat.say("Make a commit.")
    # Nothing new was removed: no notice on the page, and nothing that only this process understands is saved.
    assert report["boundary_messages"] == 0 and not report["checkpoint_started"]
    turn_record._SENT.clear()
    llama_cpp._LIVE_TOOL_TURNS.clear()
    _, report = chat.say("Thanks.")
    assert report["checkpoint_started"]


@pytest.mark.parametrize(
    "change", ["smaller window", "edited", "another server", "another request"]
)
def test_a_cut_that_no_longer_fits_the_chat_is_made_anew(chat, change):
    chat = chat()
    chat.say("Read all files.", calls = CALLS)
    if change == "smaller window":
        chat.backend._effective_context_length = WINDOW // 4
    elif change == "another server":
        chat.backend._process = object()
    elif change == "another request":
        chat.history[0]["content"] = "Read every file."
    else:
        for message in chat.history:
            for call in message.get("tool_calls") or ():
                call["id"] = "new-" + call["id"]
            if message["role"] == "tool":
                message["tool_call_id"] = "new-" + message["tool_call_id"]
    sent, report = chat.say("Make a commit.")
    assert report["checkpoint_started"]
    assert _results(_own(sent[0]))[0].startswith(COMPACTED)
    before = _own(sent[-1])
    sent, report = chat.say("Thanks.")
    assert _own(sent[0])[: len(before)] == before and not report["checkpoint_started"]


def test_a_compacted_search_is_not_reused_after_file_removal(monkeypatch):
    monkeypatch.setattr(turn_record, "_SENT", collections.OrderedDict())
    chat = ("me", "removed")
    asked = {"role": "user", "content": "Read the plan."}
    call = {"id": "c", "function": {"name": "search_knowledge_base", "arguments": "{}"}}
    result = {
        "role": "tool",
        "name": "search_knowledge_base",
        "tool_call_id": "c",
        "content": "Old plan",
    }
    run = [
        asked,
        {"role": "assistant", "content": "", "tool_calls": [call]},
        result,
        {"role": "assistant", "content": "Done."},
    ]
    note = {"role": "assistant", "content": "Extract: Old plan"}
    turn_record.TurnRecord(list, chat).remember(run, [asked], [asked, note], [asked])
    assert turn_record.TurnRecord(list, chat).goes_on(run) == [asked, note, run[-1]]
    run[2] = {**result, "content": "Passage 1 was removed."}
    assert turn_record.TurnRecord(list, chat).goes_on(run) is None


def test_another_chat_never_gets_the_prompt(monkeypatch):
    monkeypatch.setattr(turn_record, "_SENT", collections.OrderedDict())
    call = {"id": "call-1", "function": {"name": "terminal", "arguments": "{}"}}
    asked = {"role": "user", "content": "Read all files."}
    run = [asked, {"role": "assistant", "content": "", "tool_calls": [call]}]
    run += [
        {"role": "tool", "tool_call_id": "call-1", "content": "out"},
        {"role": "assistant", "content": "Done."},
    ]
    note = {"role": "assistant", "content": "a note"}
    turn_record.TurnRecord(list, ("me", "a")).remember(run, [asked], [asked, note], [asked])
    assert turn_record.TurnRecord(list, ("me", "a")).goes_on(run) == [asked, note, run[-1]]
    for other in (("me", "b"), ("you", "a"), None):
        assert turn_record.TurnRecord(list, other).goes_on(run) is None
    # Another request in the same place: the prompt starts differently.
    assert (
        turn_record.TurnRecord(list, ("me", "a")).goes_on([{**asked, "content": "x"}, *run[1:]])
        is None
    )


@pytest.mark.parametrize("saved", [True, False])
def test_a_run_made_again_never_gets_the_prompt_of_the_first(chat, saved):
    chat = chat(saved = saved, ids = "call_0")
    chat.say("Read all files.", calls = CALLS)
    chat.history, chat.rows = [], 0
    sent, _ = chat.say("Read all files.", calls = 1)
    before = [*sent[-1], ("assistant", "Done.", [])]
    sent, _ = chat.say("Make a commit.")
    assert sent[0] == [*before, ("user", "Make a commit.", [])]


@pytest.mark.parametrize("reads_again", [True, False])
def test_thinking_switched_after_the_run(chat, reads_again):
    chat = chat(template = "{% if enable_thinking %}[on]{% endif %}" * reads_again + KEEPS)
    chat.backend._supports_reasoning = True
    chat.say("Read all files.", calls = CALLS, enable_thinking = True)
    _, report = chat.say("Make a commit.", enable_thinking = False)
    assert report["checkpoint_started"] == reads_again


# Refuses an effort it does not know, and any effort while Thinking is off, as Qwen4 does.
PICKY = (
    "{% if reasoning_effort is defined and (reasoning_effort != 'low' or not enable_thinking) %}"
    "{{ raise_exception('effort') }}{% endif %}"
) + KEEPS


@pytest.mark.parametrize("effort", [*llama_cpp._REASONING_EFFORT_SCALE, None])
@pytest.mark.parametrize("thinking", [True, False, None])
def test_the_template_is_asked_with_what_is_sent(chat, thinking, effort):
    chat = chat(template = PICKY)
    chat.backend._supports_reasoning = chat.backend._supports_preserve_thinking = True
    chat.backend._reasoning_style = "enable_thinking_effort"
    chat.backend._reasoning_effort_levels = ["low"]
    asked = dict(
        enable_thinking = thinking,
        reasoning_effort = effort,
        preserve_thinking = True,
        chat_template_kwargs = {"colour": "blue"},
    )
    chat.say("Read all files.", calls = CALLS, **asked)
    run = chat.payloads[-1]
    (kept,) = turn_record._SENT.values()
    assert json.loads(kept.settings)[1] == {**run["chat_template_kwargs"], "tools": run["tools"]}
    _, report = chat.say("Make a commit.", **asked)
    assert not report["checkpoint_started"]
    assert chat.payloads[-1]["messages"][: len(run["messages"])] == run["messages"]


def test_every_effort_with_the_template_of_qwen4():
    qwen4 = (Path(__file__).parent / "data/chat_templates/qwen4.jinja").read_text(encoding = "utf-8")
    backend = llama_cpp.LlamaCppBackend.__new__(llama_cpp.LlamaCppBackend)
    flags = llama_cpp.detect_reasoning_flags(qwen4, "Qwen4")
    backend._chat_template, backend._reasoning_always_on = qwen4, False
    backend._supports_reasoning = backend._supports_preserve_thinking = True
    backend._reasoning_style = flags["reasoning_style"]
    backend._reasoning_effort_levels = flags["reasoning_effort_levels"]
    for thinking in (True, False):
        for effort in (*llama_cpp._REASONING_EFFORT_SCALE, None):
            sent = backend._sent_template_kwargs(thinking, effort, None, None)
            record = llama_cpp._earlier_record(backend, CHAT, [], sent, TOOLS)
            assert record._extends(thinking, record.sent_as), (thinking, effort)


@pytest.mark.parametrize("same", [True, False])
def test_tools_switched_after_the_run(chat, monkeypatch, same):
    """They stand at the top of the prompt, so the server would read all of it again."""
    chat = chat(template = "{% if tools %}{{ tools | tojson }}{% endif %}" + KEEPS)
    chat.say("Read all files.", calls = CALLS)
    if not same:
        monkeypatch.setitem(globals(), "TOOLS", TOOLS[1:])
    _, report = chat.say("Make a commit.")
    assert report["checkpoint_started"] is not same


@pytest.mark.parametrize("switched", ["tools", "thinking"])
def test_a_chat_that_left_the_run_does_not_return_to_it(chat, monkeypatch, switched):
    top = "{% if tools %}{{ tools | tojson }}{% endif %}{% if enable_thinking %}[on]{% endif %}"
    chat = chat(template = top + KEEPS, saved = False)
    chat.backend._supports_reasoning = True
    (*_, run), _ = chat.say("Read all files.", calls = CALLS, enable_thinking = True)
    with monkeypatch.context() as other:
        if switched == "tools":
            other.setitem(globals(), "TOOLS", TOOLS[:1])
        chat.say("Make a commit.", enable_thinking = switched == "tools")
    sent, _ = chat.say("Thanks.", enable_thinking = True)
    assert sent[0][: len(run)] != run


@pytest.mark.parametrize("asked", [True, False])
def test_a_tool_offered_once_leaves_the_prompt_of_the_run(chat, monkeypatch, asked):
    once = [{"type": "function", "function": {"name": "render_html", "parameters": {}}}]
    monkeypatch.setitem(globals(), "TOOLS", TOOLS + once)
    chat = chat(template = "{% if tools %}{{ tools | tojson }}{% endif %}" + KEEPS)
    if asked:
        monkeypatch.setattr(
            "core.inference.tool_loop_controller.ToolLoopController.finished_tools", {"render_html"}
        )
    chat.say("Read all files.", calls = CALLS)
    _, report = chat.say("Make a commit.")
    assert report["checkpoint_started"] is asked


def test_a_message_that_forbids_tools_is_sent_without_them(chat):
    chat = chat(template = "{% if tools %}{{ tools | tojson }}{% endif %}" + KEEPS)
    (*_, run), _ = chat.say("Read all files.", calls = CALLS)
    sent, _ = chat.say("Thanks.", tool_choice = "none")
    assert "tools" not in chat.payloads[-1] and sent[0][: len(run)] != run


def test_a_template_file_given_to_the_server_is_the_one_asked(tmp_path):
    backend = llama_cpp.LlamaCppBackend.__new__(llama_cpp.LlamaCppBackend)
    backend._chat_template, own = KEEPS, tmp_path / "own.jinja"
    own.write_text(STRIPS, encoding = "utf-8")
    for args, extends in (
        (None, True),
        (["--chat-template-file", str(own)], False),
        (["--chat-template", "chatml"], False),
    ):
        backend._extra_args = args
        record = llama_cpp._earlier_record(backend, CHAT, [], None, None)
        assert record._extends(True, record.sent_as) is extends


@pytest.mark.parametrize("day", ["strftime_now('%d %B %Y')", "date_string", "datetime"])
def test_a_template_that_prints_the_day(day):
    probe = "{{ %s }}" % day + KEEPS
    days = [json.dumps([day, {}]) for day in ("2026-12-27", "2026-12-28")]
    assert llama_cpp._next_message_extends(probe, True, days[0], days[0])
    assert not llama_cpp._next_message_extends(probe, True, *days)


def test_what_was_looked_up_inside_a_question_stays_there(chat, monkeypatch):
    monkeypatch.setitem(globals(), "TOOLS", TOOLS[:1])
    chat = chat(reserve = 1000)
    chat.say("The allotment key hangs behind the blue watering can.")
    chat.say("Give me a recipe for pea soup. " * 8)
    chat.say("Read all files about the allotment key.", calls = 37)
    for text in ("Make a commit about the allotment key.", "Thanks.", "Bye."):
        before, first = chat.payloads[-1]["messages"], len(chat.payloads)
        assert "<recalled_conversation>" in str(before)
        chat.say(text)
        assert chat.payloads[first]["messages"][: len(before)] == before


def test_a_compaction_that_removes_a_look_up_keeps_the_same_calls_later(chat):
    chat = chat(reserve = 2048)
    chat.say("The allotment key hangs behind the blue watering can.")
    chat.say("Read all files about the allotment key.", calls = 45)
    assert _look_ups(chat.payloads[-1]["messages"])
    sent, report = chat.say("Read all files.", calls = 10)
    assert report["checkpoint_started"]
    before = _own(sent[-1])
    sent, report = chat.say("Thanks.")
    assert not report["checkpoint_started"] and _own(sent[0])[: len(before)] == before


def test_the_page_counts_the_prompt_that_goes_on(chat, monkeypatch):
    from models.inference import ChatCountTokensRequest
    from routes import inference

    chat = chat()
    chat.say("Read all files.", calls = CALLS)
    chat.backend._supports_tools, chat.backend._is_diffusion = True, False
    asked = [*chat.history, {"role": "user", "content": "Bye."}]
    request = ChatCountTokensRequest(
        model = "m",
        messages = asked,
        thread_id = CHAT,
        context_overflow = "truncate_oldest",
        enable_tools = True,
    )
    counted, *_ = inference._count_chat_context_tokens(
        chat.backend, request, asked, TOOLS, None, None
    )
    before = _tokens(chat.payloads[-1]["messages"])
    done = [{"role": "assistant", "content": "Done."}, asked[-1]]
    assert counted == before + _tokens(done)


@pytest.mark.parametrize("differs", ["the call", "what it printed", "an earlier turn"])
def test_two_temporary_chats_that_open_the_same_way(chat, monkeypatch, differs):
    chat = chat(saved = False, ids = "call_0")
    chat.say("Look.", calls = 1)
    chat.say("Read all files.", calls = CALLS)
    record = dict(turn_record._SENT)
    cut = next(iter(record.values())).cut["function"]["arguments"]
    other = [dict(message) for message in chat.history]
    asked = max(i for i, m in enumerate(other) if m["role"] == "user")
    call = {"id": "call_0", "type": "function", "function": {"name": "terminal", "arguments": cut}}
    if differs == "the call":
        call["function"] = {"name": "terminal", "arguments": '{"command": "ls"}'}
    printed = "x" if differs == "what it printed" else chat.output(json.loads(cut)["command"])
    if differs == "an earlier turn":
        other[2]["content"] = "x"
    other[asked + 1 :] = [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_0", "name": "terminal", "content": printed},
        {"role": "assistant", "content": "Done."},
    ]
    chat.history = list(other)
    sent, report = chat.say("Make a commit.")
    assert sent[0] == [*map(_plain, other), ("user", "Make a commit.", [])] and not report
    assert turn_record._SENT == record


@pytest.mark.parametrize("why", ["queued", "skipped", "asked"])
def test_a_message_that_cannot_ask_goes_on_from_the_run(chat, monkeypatch, why):
    from models.inference import ChatCompletionRequest
    from routes.inference import _select_request_tools

    async def offered(text, **fields):
        request = ChatCompletionRequest(
            model = "m",
            messages = [*chat.history, {"role": "user", "content": text}],
            enabled_tools = ["terminal", "ask_user"],
            thread_id = CHAT,
            context_overflow = "truncate_oldest",
            **fields,
        )
        listed = await _select_request_tools(request, tools_on = True, mcp_allowed = False)
        return listed, tools._ask_user_result(question).startswith("Asked the user:")

    # The page saves a message before it sends it.
    monkeypatch.setattr("routes.inference._thread_may_archive", lambda _payload: True)
    question = {"question": "Which colour?", "options": ["Red", "Blue"]}
    chat = chat(template = "{% if tools %}{{ tools | tojson }}{% endif %}" + KEEPS)
    listed, asks = asyncio.run(offered("Read all files."))
    sent, report = chat.say(
        "Read all files.",
        calls = CALLS,
        tools = listed,
        ends_with = None if why == "queued" else question,
    )
    assert asks and report["checkpoint_started"] and len(_results(sent[-1])) < CALLS
    if why == "asked":
        sent, _ = chat.say("Red.", tools = listed, ends_with = question)
    fields = {} if why == "asked" else {"no_questions": why}
    listed, asks = asyncio.run(offered("Go on.", **fields))
    after, report = chat.say("Go on.", tools = listed)
    assert not asks and not report["checkpoint_started"]
    before = _own(sent[-1])
    assert _own(after[0])[: len(before)] == before
