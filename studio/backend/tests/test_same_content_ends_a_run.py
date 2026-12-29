# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Calls that differ, but keep giving the same content: the model is told, and the run ends."""

import json
import sys
from pathlib import Path

import pytest
from core.inference.tool_loop_controller import ToolLoopController

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_llama_cpp_tool_loop as gguf  # noqa: E402
import test_safetensors_tool_loop as native  # noqa: E402
import test_studio_tool_loop as connected  # noqa: E402

PAGE = "The milk stands in the office, where Daniel put it in the morning. " * 5
TOOLS = [{"type": "function", "function": {"name": "terminal"}}]


def _grep(n):
    return "terminal", {"command": f"grep milk notes.txt | grep office -A{n} -B{n}"}


def _gguf(monkeypatch, calls):
    streams = [
        [gguf._tool_call_sse(*call, f"c{n}", 0), gguf._done()] for n, call in enumerate(calls)
    ]
    payloads = []
    backend = gguf._make_backend(
        monkeypatch, [*streams, [gguf._sse({"content": "Answer."}), gguf._done()]], payloads
    )
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_args, **_kwargs: 100)
    gguf._record_tool_calls(monkeypatch, PAGE)
    gguf._run_tool_loop(
        backend, [{"role": "user", "content": "go"}], TOOLS, max_tool_iterations = 9999
    )
    return [p["messages"] for p in payloads], payloads[-1].get("tool_choice") in (None, "none")


def _native(_monkeypatch, calls):
    asked = []

    def single_turn(messages, active_tools = None):
        name, arguments = calls[len(asked)] if active_tools and len(asked) < len(calls) else (0, 0)
        asked.append(list(messages))
        call = json.dumps({"name": name, "arguments": arguments})
        yield f"<tool_call>{call}</tool_call>" if name else "Answer."

    events = list(
        native.run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "go"}],
            tools = TOOLS,
            execute_tool = native.FakeExecuteTool([PAGE] * len(calls)),
            max_tool_iterations = 9999,
        )
    )
    return asked, "Answer." in "".join(e["text"] for e in events if e.get("type") == "content")


def _connected(monkeypatch, calls):
    monkeypatch.setattr(connected.loop_mod, "execute_tool", lambda *_a, **_k: PAGE)
    monkeypatch.setattr(connected.loop_mod, "build_rag_autoinject", lambda *_a, **_k: None)

    def reply(n, name, arguments):
        function = {"name": name, "arguments": json.dumps(arguments)}
        call = {"index": 0, "id": f"c{n}", "type": "function", "function": function}
        finish = connected._sse(finish = "tool_calls")
        return [connected._sse({"tool_calls": [call]}), finish, connected._DONE]

    answer = [
        connected._sse({"content": "Answer."}),
        connected._sse(finish = "stop"),
        connected._DONE,
    ]
    transport = connected.FakeTransport([*(reply(n, *c) for n, c in enumerate(calls)), answer])
    connected._run(transport, tools = TOOLS, max_calls = 9999)
    last = transport.requests[-1]
    return [r["messages"] for r in transport.requests], not last["tools"] or last[
        "tool_choice"
    ] == "none"


@pytest.mark.parametrize("run", [_gguf, _native, _connected])
def test_a_command_with_another_number_each_time_ends_with_an_answer(monkeypatch, run):
    prompts, asked_to_answer = run(monkeypatch, [_grep(n) for n in range(100)])
    # 50 calls, and the pass for the answer.
    assert len(prompts) == 51 and asked_to_answer
    results = [str(m["content"]) for m in prompts[-1] if m["role"] == "tool"]
    told = [n for n, text in enumerate(results, 1) if "although they differ" in text]
    assert told == list(range(3, 50, 5))
    assert "for the last 3 calls" in results[2] and results[3] == results[4]


@pytest.mark.parametrize("run", [_gguf, _native, _connected])
def test_searches_that_find_nothing_end_with_an_answer(monkeypatch, run):
    empty, search = "No results found.", {"type": "function", "function": {"name": "web_search"}}
    monkeypatch.setitem(globals(), "PAGE", empty)
    monkeypatch.setitem(globals(), "TOOLS", [search])
    prompts, asked_to_answer = run(
        monkeypatch, [("web_search", {"query": f"disk alert {n}"}) for n in range(100)]
    )
    assert len(prompts) == 51 and asked_to_answer
    assert {str(m["content"]) for m in prompts[-1] if m["role"] == "tool"} == {empty}


class _Run:
    def __init__(self):
        self.controller = ToolLoopController(tools = None)
        self.n = 0

    def __call__(
        self,
        text,
        name = "terminal",
        waited = False,
        **arguments,
    ):
        self.n += 1
        arguments = arguments or {"command": f"step {self.n}"}
        call = {"id": f"c{self.n}", "function": {"name": name, "arguments": arguments}}
        self.controller.begin_batch()
        decision = self.controller.prepare_call(call)
        assert decision.should_execute
        object.__setattr__(decision, "waited", waited)
        return self.controller.record_result(decision, text).result

    @property
    def ended(self):
        return self.controller.force_final_answer


@pytest.mark.parametrize(
    "between", [["Edited app.py"], ["A new page. " * 40], ["Error: no such file"]]
)
def test_something_new_in_between_starts_the_count_again(between):
    run = _Run()
    for n in range(60):
        assert run(PAGE) == PAGE and run(PAGE) == PAGE
        for text in between:
            assert run(f"{text} {n}") == f"{text} {n}"
    assert not run.ended


@pytest.mark.parametrize("text", ["OK", "(no output)", "Created notes.txt (12 lines)"])
def test_short_results_are_left_alone(text):
    run = _Run()
    assert [run(text) for _ in range(100)] == [text] * 100
    assert not run.ended


@pytest.mark.parametrize("name", ["web_search", "search_conversation", "read_skill"])
@pytest.mark.parametrize("waited", [False, True])
def test_look_ups_that_find_nothing_end_without_a_line(name, waited):
    run, empty = _Run(), "No results found."
    for n in range(50):
        assert not run.ended
        assert run(empty, name = name, waited = waited, query = f"milk {n}") == empty
    assert run.ended


def test_a_search_that_finds_something_starts_the_count_again():
    run = _Run()
    for n in range(200):
        run(
            f"Hit {n}" if n % 40 == 39 else "No results found.",
            name = "web_search",
            query = f"milk {n}",
        )
    assert not run.ended


def test_short_answers_of_an_mcp_tool_that_only_reads_are_left_alone(monkeypatch):
    monkeypatch.setattr("core.inference.tool_facts._mcp_reads", {"mcp__shop__find"})
    run = _Run()
    assert [run("OK", name = "mcp__shop__find", id = n) for n in range(100)] == ["OK"] * 100
    assert not run.ended


def test_calls_that_waited_are_left_alone():
    run = _Run()
    assert [run(PAGE, waited = True) for _ in range(100)] == [PAGE] * 100
    assert not run.ended


def test_changes_confirmed_in_the_same_words_are_left_alone():
    run = _Run()
    told = [run(PAGE, name = "mcp__shop__update_price", article = n) for n in range(100)]
    assert told == [PAGE] * 100 and not run.ended


@pytest.mark.parametrize("name", ["mcp__shop__find", "web_search", "python"])
def test_every_tool_that_reads_is_counted(monkeypatch, name):
    monkeypatch.setattr("core.inference.tool_facts._mcp_reads", {"mcp__shop__find"})
    run = _Run()
    for n in range(50):
        assert not run.ended
        run(PAGE, name = name, query = f"milk {n}")
    assert run.ended


def test_edits_with_the_same_receipt_are_left_alone():
    run = _Run()
    assert [run(PAGE, name = "edit_file", path = f"{n}/a.py") for n in range(100)] == [PAGE] * 100
    assert not run.ended


@pytest.mark.parametrize(
    ("name", "suffix", "ends"),
    [
        ("python", '\n__FILES__:[{{"name": "plot{n}.png", "size": 9}}]', False),
        ("terminal", '\n__FILES__:[{{"name": "plot.png", "size": 9}}]', True),
        ("mcp__shop__find", "\n__MCP_IMAGES__:{image}", False),
        (
            "web_search",
            '\n__WEB_IMAGES__:[{{"id": "{n:012x}", "title": "", "domain": "", "source": ""}}]',
            True,
        ),
    ],
)
def test_only_another_file_or_picture_is_new_work(monkeypatch, name, suffix, ends):
    monkeypatch.setattr("core.inference.tool_facts._mcp_reads", {"mcp__shop__find"})
    run = _Run()
    for n in range(60):
        image = json.dumps([{"mimeType": "image/png", "data": f"{n:04d}"}])
        text = PAGE + suffix.format(n = n, image = image)
        shown = run(text, name = name, query = f"step {n}")
        assert ends or shown == text
        assert shown.startswith(PAGE.rstrip()) and shown.endswith(text[len(PAGE) :])
    assert run.ended == ends


def test_pages_read_again_after_a_compaction_are_left_alone():
    run = _Run()
    pages = [f"Page {n}. {PAGE}" for n in range(40)]
    for reader in ("cat", "sed -n p", "head -n 999"):
        assert [run(page, command = f"{reader} {n}") for n, page in enumerate(pages)] == pages
    assert not run.ended


def test_two_results_in_turns_end_too():
    run = _Run()
    shown = [run(text) for _ in range(25) for text in (PAGE, PAGE[::-1])]
    # 51 with the first of the other one; none is told that the last calls gave exactly this.
    assert not run.ended and shown == [PAGE, PAGE[::-1]] * 25
    run(PAGE)
    assert run.ended


def test_the_note_stands_before_the_files_of_a_card():
    run = _Run()
    files = '\n__FILES__:[{"name": "plot.png", "size": 9}]'
    text = [run(PAGE + files) for _ in range(3)][-1]
    assert text.endswith(files) and "although they differ.]" + files in text
