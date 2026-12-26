# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A call written twice in one reply runs once and is not counted as a repeat the model was told about."""

import json
import sys
from pathlib import Path

import pytest
from core.inference.tool_loop_controller import ToolLoopController

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_llama_cpp_tool_loop as gguf  # noqa: E402
import test_safetensors_tool_loop as native  # noqa: E402
import test_studio_tool_loop as connected  # noqa: E402

SEARCH, READ = ("web_search", {"query": "how to read logs"}), ("terminal", {"command": "cat 1.log"})
OTHER = ("web_search", {"query": "log formats"})
TOOLS = [{"type": "function", "function": {"name": name}} for name in ("web_search", "terminal")]


def _gguf(monkeypatch, replies):
    streams = [
        [
            *(gguf._tool_call_sse(*call, f"c{n}_{i}", i) for i, call in enumerate(reply)),
            gguf._done(),
        ]
        for n, reply in enumerate(replies)
    ]
    payloads = []
    backend = gguf._make_backend(
        monkeypatch, [*streams, [gguf._sse({"content": "Answer."}), gguf._done()]], payloads
    )
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_args, **_kwargs: 100)
    ran = gguf._record_tool_calls(monkeypatch, "result")
    gguf._run_tool_loop(backend, [{"role": "user", "content": "go"}], TOOLS, max_tool_iterations = 99)
    return ran, len(payloads)


def _native(_monkeypatch, replies):
    asked = []

    def single_turn(messages, active_tools = None):
        reply = replies[len(asked)] if active_tools and len(asked) < len(replies) else []
        asked.append(messages)
        yield (
            "".join(
                f"<tool_call>{json.dumps({'name': name, 'arguments': arguments})}</tool_call>"
                for name, arguments in reply
            )
            or "Answer."
        )

    run = native.FakeExecuteTool(["result"] * 99)
    list(
        native.run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "go"}],
            tools = TOOLS,
            execute_tool = run,
            max_tool_iterations = 99,
        )
    )
    return run.calls, len(asked)


def _connected(monkeypatch, replies):
    ran = []
    monkeypatch.setattr(
        connected.loop_mod, "execute_tool", lambda name, args, **_: ran.append((name, args)) or "ok"
    )
    monkeypatch.setattr(connected.loop_mod, "build_rag_autoinject", lambda *_a, **_k: None)

    def call(n, i, name, arguments):
        function = {"name": name, "arguments": json.dumps(arguments)}
        return {"index": i, "id": f"c{n}_{i}", "type": "function", "function": function}

    transport = connected.FakeTransport(
        [
            [
                connected._sse({"tool_calls": [call(n, i, *c) for i, c in enumerate(reply)]}),
                connected._sse(finish = "tool_calls"),
                connected._DONE,
            ]
            for n, reply in enumerate(replies)
        ]
        + [[connected._sse({"content": "Answer."}), connected._sse(finish = "stop"), connected._DONE]]
    )
    connected._run(transport, tools = TOOLS, max_calls = 99)
    return ran, len(transport.requests)


LOOPS = pytest.mark.parametrize("run", [_gguf, _native, _connected])


@LOOPS
def test_after_a_double_and_one_repeat_the_model_still_has_its_tools(monkeypatch, run):
    ran, _ = run(monkeypatch, [[SEARCH, SEARCH], [SEARCH], [READ]])
    assert ran == [SEARCH, READ]


@LOOPS
@pytest.mark.parametrize("reply", [[SEARCH, SEARCH], [SEARCH, OTHER], [SEARCH, OTHER, SEARCH]])
def test_the_same_calls_in_every_reply_still_end_the_run(monkeypatch, run, reply):
    ran, requests = run(monkeypatch, [reply] * 30)
    # Run, refused, refused again; then the answer.
    assert requests == 4
    assert sorted(map(str, ran)) == sorted(set(map(str, reply)))


@LOOPS
@pytest.mark.parametrize("doubled", [False, True])
def test_new_calls_beside_a_repeat_do_not_keep_the_run_going(monkeypatch, run, doubled):
    replies = [
        [*[SEARCH] * (1 + doubled), ("web_search", {"query": f"new {n}"})] for n in range(30)
    ]
    ran, requests = run(monkeypatch, replies)
    # Tools are gone after the third reply: one pass is left, and a call in it does not run.
    assert (len(ran), requests) == (4, 4)


def test_a_repeat_is_counted_once_per_reply():
    controller = ToolLoopController(tools = None)

    def ask(call_id):
        call = {"id": call_id, "function": {"name": SEARCH[0], "arguments": SEARCH[1]}}
        decision = controller.prepare_call(call)
        if decision.should_execute:
            return controller.record_result(decision, "result").executed
        return controller.record_noop(decision).executed

    ended = []
    for reply in range(3):
        controller.begin_batch()
        assert [ask(f"c{reply}_{i}") for i in range(3)] == [not reply, False, False]
        ended.append(controller.force_final_answer)
    assert ended == [False, False, True]
