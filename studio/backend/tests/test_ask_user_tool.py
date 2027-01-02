# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
for _entry in (str(Path(_TESTS_DIR).parent), _TESTS_DIR):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from core.inference import tools as tools_mod
from core.inference.tool_loop_controller import ToolLoopController
from core.inference.tools import ASK_USER_TOOL, ask_user_options
from llama_backend_double import FakeLlamaCppBackend

QUESTION = {"question": "Which framework?", "options": ["React", "Vue", "Svelte"]}
LONG_OPTIONS = [
    "Optimistic sync: "
    + "changes save locally first and upload once a connection is back, " * 3
    + end
    for end in ("last write wins.", "conflicts are merged by hand.")
]


def _ask_result(name, arguments, **_kwargs):
    assert name == "ask_user"
    return tools_mod._ask_user_result(arguments)


def test_a_shown_question_lists_its_options():
    result = tools_mod._ask_user_result(QUESTION)
    assert result.startswith("Asked the user: Which framework?")
    assert "React; Vue; Svelte" in result


@pytest.mark.parametrize(
    "raw, expected",
    [
        (["React", "react", " Vue "], ["React", "Vue"]),
        ('["A", "B"]', ["A", "B"]),
        ("1. Yes\n2. No", ["Yes", "No"]),
        ("Small | Large", ["Small", "Large"]),
        ([{"label": "X"}, {"text": "Y"}, None, True], ["X", "Y"]),
        (["a", "b", "c", "d", "e"], ["a", "b", "c", "d"]),
        ("not a list", ["not a list"]),
        (7, []),
    ],
)
def test_options_are_normalized(raw, expected):
    assert ask_user_options(raw) == expected


def test_long_options_are_shown_whole():
    assert all(120 < len(option) <= 400 for option in LONG_OPTIONS)
    result = tools_mod._ask_user_result({"question": "Which sync?", "options": LONG_OPTIONS})
    assert result.startswith("Asked the user:")
    assert "; ".join(LONG_OPTIONS) in result


def test_options_over_the_limit_are_refused_not_cut():
    from core.inference.tool_loop_controller import is_tool_error

    shown = tools_mod._ask_user_result({"question": "Pick?", "options": ["a" * 400, "B"]})
    assert "a" * 400 in shown
    refused = tools_mod._ask_user_result({"question": "Pick?", "options": ["a" * 401, "B"]})
    assert is_tool_error(refused)
    assert "400" in refused


@pytest.mark.parametrize("gap", ["\n", "\r\n", "\n\n"])
def test_a_short_question_may_follow_a_line_of_context(gap):
    question = f"Staging is broken.{gap}Where should I deploy?\n"
    result = tools_mod._ask_user_result({"question": question, "options": ["Staging", "Nowhere"]})
    assert result.startswith("Asked the user: Staging is broken. Where should I deploy?")


@pytest.mark.parametrize(
    "context",
    [
        "Two suppliers use the same product codes, and 312 rows clash.\n" * 5,
        "The import stopped halfway:\n- Supplier A is saved\n- Supplier B is waiting\n",
    ],
)
def test_a_question_may_follow_several_lines_of_context(context):
    question = f"{context}How should I handle the clashing rows?"
    result = tools_mod._ask_user_result({"question": question, "options": ["Keep both", "Skip"]})
    assert result.startswith("Asked the user:")


def test_a_question_over_the_limit_is_told_the_limit():
    from core.inference.tool_loop_controller import is_tool_error

    options = ["Yes", "No"]
    shown = tools_mod._ask_user_result({"question": "a" * 799 + "?", "options": options})
    assert shown.startswith("Asked the user:")
    refused = tools_mod._ask_user_result({"question": "a" * 800 + "?", "options": options})
    assert is_tool_error(refused)
    assert "800" in refused


def test_a_question_padded_with_blank_lines_is_checked_quickly():
    question = "Staging is broken." + "\n" * 40_000 + "Where should I deploy?"
    started = time.perf_counter()
    result = tools_mod._ask_user_result({"question": question, "options": ["Staging", "Nowhere"]})
    assert time.perf_counter() - started < 5
    assert result.startswith("Asked the user: Staging is broken. Where should I deploy?")


def test_lone_surrogates_never_reach_the_stored_result():
    options = ask_user_options(["whole \U0001f600 emoji", "half \ud83d emoji"])
    assert options == ["whole \U0001f600 emoji", "half \ufffd emoji"]
    result = tools_mod._ask_user_result({"question": "Pick \udc00?", "options": options})
    assert result.startswith("Asked the user: Pick \ufffd?")
    result.encode("utf-8")


@pytest.mark.parametrize(
    "arguments",
    [
        {"question": "", "options": ["A", "B"]},
        {"question": "Pick?", "options": ["Only"]},
        {"question": "Pick?"},
    ],
)
def test_an_unusable_question_is_an_error_the_model_can_fix(arguments):
    from core.inference.tool_loop_controller import is_tool_error
    assert is_tool_error(tools_mod._ask_user_result(arguments))


def test_it_never_asks_for_approval():
    assert tools_mod.never_needs_approval("ask_user")
    assert not tools_mod.is_potentially_unsafe_tool_call("ask_user", QUESTION)


def test_the_controller_ends_the_turn_once_and_refuses_a_second_question():
    controller = ToolLoopController(tools = [ASK_USER_TOOL])
    controller.begin_batch()
    first = controller.prepare_call(
        {"id": "a", "function": {"name": "ask_user", "arguments": json.dumps(QUESTION)}}
    )
    assert first.should_execute
    assert not controller.asked_user
    controller.record_result(first, tools_mod._ask_user_result(QUESTION))
    assert controller.asked_user

    second = controller.prepare_call(
        {
            "id": "b",
            "function": {
                "name": "ask_user",
                "arguments": json.dumps({"question": "Another?", "options": ["X", "Y"]}),
            },
        }
    )
    assert not second.should_execute
    assert "ask_user already asked" in controller.record_noop(second).result


def test_a_failed_question_does_not_end_the_turn():
    controller = ToolLoopController(tools = [ASK_USER_TOOL])
    decision = controller.prepare_call(
        {"id": "a", "function": {"name": "ask_user", "arguments": '{"question": "Q?"}'}}
    )
    controller.record_result(decision, tools_mod._ask_user_result({"question": "Q?"}))
    assert not controller.asked_user


def _offered(
    *,
    ui_events = True,
    tools_on = True,
    **fields,
):
    from models.inference import ChatCompletionRequest
    from routes.inference import _select_request_tools

    payload = ChatCompletionRequest(
        model = "local-model", messages = [{"role": "user", "content": "hi"}], **fields
    )
    tools = asyncio.run(
        _select_request_tools(payload, tools_on = tools_on, mcp_allowed = False, ui_events = ui_events)
    )
    return "ask_user" in [tool["function"]["name"] for tool in tools]


def test_offered_when_the_studio_chat_names_it():
    assert _offered(enabled_tools = ["web_search", "ask_user"])
    assert _offered(enabled_tools = ["ask_user"], tools_on = False, deep_research_armed = True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled_tools": ["web_search"]},
        {"enabled_tools": None},
        {"enabled_tools": ["ask_user"], "ui_events": False},
        {"enabled_tools": ["ask_user"], "tools_on": False},
        {"enabled_tools": ["ask_user"]},
        {"enabled_tools": ["image_generation", "ask_user"]},
    ],
)
def test_not_offered_elsewhere(kwargs):
    assert not _offered(**kwargs)


@pytest.mark.parametrize("hosted", [["image_generation"], ["web_fetch", "code_execution"]])
def test_naming_it_keeps_a_hosted_only_request_with_the_provider(hosted):
    from models.inference import ChatCompletionRequest
    from routes.inference import _selects_only_provider_hosted_tools

    def hosted_only(names):
        payload = ChatCompletionRequest(
            model = "gpt",
            messages = [{"role": "user", "content": "hi"}],
            enable_tools = True,
            enabled_tools = names,
        )
        return _selects_only_provider_hosted_tools(payload, "openai", [])

    assert hosted_only(hosted) is True
    assert hosted_only(hosted + ["ask_user"]) is True
    assert hosted_only(hosted + ["python", "ask_user"]) is False


def test_not_offered_when_tools_are_disabled_for_the_server(monkeypatch):
    monkeypatch.setattr("state.tool_policy.get_tool_policy", lambda: False)
    assert not _offered(enabled_tools = ["web_search", "ask_user"])


def test_guidance_mentions_it_only_when_offered():
    from routes.inference import _build_tool_action_nudge

    web = {"type": "function", "function": {"name": "web_search"}}
    assert "ask_user" in _build_tool_action_nudge(tools = [web, ASK_USER_TOOL], model_name = "m")
    assert "ask_user" in _build_tool_action_nudge(tools = [ASK_USER_TOOL], model_name = "m")
    assert "ask_user" not in _build_tool_action_nudge(tools = [web], model_name = "m")


def test_the_gguf_loop_ends_the_turn_after_asking(monkeypatch):
    import test_llama_cpp_tool_loop as harness

    stream = harness._structured_tool_call("ask_user", QUESTION, "call_ask")
    backend, payloads = harness._backend_and_payloads(monkeypatch, [stream])
    monkeypatch.setattr("core.inference.tools.execute_tool", _ask_result)

    events = harness._run_tool_loop(
        backend,
        [{"role": "user", "content": "Build me a frontend."}],
        [ASK_USER_TOOL],
        max_tool_iterations = 5,
        permission_mode = "ask",
        confirm_tool_calls = True,
    )

    assert len(payloads) == 1
    ends = [e for e in events if e.get("type") == "tool_end"]
    assert [e["tool_name"] for e in ends] == ["ask_user"]
    assert ends[0]["result"].startswith("Asked the user:")
    assert not any(e.get("type") == "content" and e.get("text") for e in events)
    assert events[-1]["type"] == "metadata"
    assert events[-1]["finish_reason"] == "stop"


def test_the_gguf_loop_keeps_the_question_pass_in_context_usage(monkeypatch):
    import test_llama_cpp_tool_loop as harness

    stream = [
        harness._tool_call_sse("ask_user", QUESTION, "call_ask"),
        harness._usage_done({"prompt_tokens": 1000, "completion_tokens": 600}, "tool_calls"),
    ]
    backend, _ = harness._backend_and_payloads(monkeypatch, [stream])
    monkeypatch.setattr("core.inference.tools.execute_tool", _ask_result)

    events = harness._run_tool_loop(
        backend, [{"role": "user", "content": "hi"}], [ASK_USER_TOOL], max_tool_iterations = 5
    )

    usage = events[-1]["usage"]
    assert usage["completion_tokens"] == 600
    assert usage["context_tokens"] == 1600


def test_the_gguf_loop_still_continues_after_a_bad_question(monkeypatch):
    import test_llama_cpp_tool_loop as harness

    bad = harness._structured_tool_call("ask_user", {"question": "Q?", "options": []}, "c1")
    answer = [harness._sse({"content": "Going with React."}), harness._done()]
    backend, payloads = harness._backend_and_payloads(monkeypatch, [bad, answer])
    monkeypatch.setattr("core.inference.tools.execute_tool", _ask_result)

    events = harness._run_tool_loop(
        backend, [{"role": "user", "content": "hi"}], [ASK_USER_TOOL], max_tool_iterations = 5
    )

    assert len(payloads) == 2
    assert "Going with React." in "".join(
        e.get("text", "") for e in events if e.get("type") == "content"
    )


def test_the_gguf_loop_lets_the_model_shorten_options_that_are_too_long(monkeypatch):
    import test_llama_cpp_tool_loop as harness

    too_long = {"question": "Which sync?", "options": ["a" * 401, "b" * 401]}
    retry = {"question": "Which sync?", "options": LONG_OPTIONS}
    backend, payloads = harness._backend_and_payloads(
        monkeypatch,
        [
            harness._structured_tool_call("ask_user", too_long, "c1"),
            harness._structured_tool_call("ask_user", retry, "c2"),
        ],
    )
    monkeypatch.setattr("core.inference.tools.execute_tool", _ask_result)

    events = harness._run_tool_loop(
        backend, [{"role": "user", "content": "hi"}], [ASK_USER_TOOL], max_tool_iterations = 5
    )

    assert len(payloads) == 2
    refused, shown = [e["result"] for e in events if e.get("type") == "tool_end"]
    assert refused.startswith("Error:")
    assert "; ".join(LONG_OPTIONS) in shown


def test_the_safetensors_loop_ends_the_turn_after_asking():
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    calls = []
    turns = iter(
        ['<tool_call>{"name": "ask_user", "arguments": ' + json.dumps(QUESTION) + "}</tool_call>"]
    )

    def single_turn(_messages, **_kwargs):
        yield next(turns)

    def execute(name, arguments, **_kwargs):
        calls.append(name)
        return tools_mod._ask_user_result(arguments)

    events = list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Build me a frontend."}],
            tools = [ASK_USER_TOOL],
            execute_tool = execute,
        )
    )

    assert calls == ["ask_user"]
    assert [e["tool_name"] for e in events if e["type"] == "tool_end"] == ["ask_user"]
    assert events[-1] == {"type": "status", "text": ""}


@pytest.mark.parametrize("follow_up", ["ask_user", "deep_research"])
def test_the_provider_loop_ends_the_turn_after_asking(monkeypatch, follow_up):
    import test_studio_tool_loop as harness
    from core.inference import studio_tool_loop as loop_mod

    monkeypatch.setattr(loop_mod, "execute_tool", _ask_result)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    call = {
        "index": 0,
        "id": "c1",
        "function": {"name": "ask_user", "arguments": json.dumps(QUESTION)},
    }
    second = {**call, "index": 1, "id": "c2"}
    if follow_up == "deep_research":
        second["function"] = {"name": follow_up, "arguments": '{"question":"Compare frameworks"}'}
    transport = harness.FakeTransport(
        [
            [
                harness._sse({"tool_calls": [call, second]}),
                harness._sse(finish = "tool_calls"),
                harness._DONE,
            ],
            [harness._sse({"content": "should not run"}), harness._DONE],
        ]
    )

    lines = harness._run(transport, tools = [ASK_USER_TOOL, tools_mod.DEEP_RESEARCH_TOOL])

    assert len(transport.requests) == 1
    ends = harness._events(lines, "tool_end")
    assert len(ends) == 2
    if follow_up == "deep_research":
        assert "did not run" in ends[-1]["result"]
    assert ends[0]["result"].startswith("Asked the user:")
    assert all(not end["result"].startswith("Asked the user:") for end in ends[1:])
    assert "should not run" not in harness._visible_text(lines)


def _asked(question = "Which?"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c",
                "type": "function",
                "function": {"name": "ask_user", "arguments": json.dumps(QUESTION)},
            }
        ],
    }


def _tool_result():
    return {"role": "tool", "tool_call_id": "c", "content": "Asked the user: Which?"}


def test_two_questions_in_a_row_keep_the_tool_and_show_no_third():
    from models.inference import ChatCompletionRequest
    from routes.inference import _ask_user_streak, _select_request_tools

    one = [
        {"role": "user", "content": "Plan a trip."},
        _asked(),
        _tool_result(),
        {"role": "user", "content": "City"},
    ]
    two = [
        *one[:-1],
        {"role": "user", "content": "City"},
        _asked(),
        _tool_result(),
        {"role": "user", "content": "Paris"},
    ]
    answered = [
        *two,
        {"role": "assistant", "content": "Here is your plan."},
        {"role": "user", "content": "Thanks"},
    ]

    def shows(messages):
        payload = ChatCompletionRequest(
            model = "local-model", messages = messages, enabled_tools = ["web_search", "ask_user"]
        )
        return asyncio.run(_ask(payload))

    async def _ask(payload):
        tools = await _select_request_tools(payload, tools_on = True, mcp_allowed = False)
        assert ASK_USER_TOOL in tools
        return tools_mod._ask_user_result(QUESTION).startswith("Asked the user:")

    assert _ask_user_streak(ChatCompletionRequest(model = "m", messages = one).messages) == 1
    assert shows(one)
    assert _ask_user_streak(ChatCompletionRequest(model = "m", messages = two).messages) == 2
    assert not shows(two)
    assert _ask_user_streak(ChatCompletionRequest(model = "m", messages = answered).messages) == 0
    assert shows(answered)


def test_only_shown_unanswered_questions_count_toward_the_streak():
    from models.inference import ChatCompletionRequest
    from routes.inference import _ask_user_streak

    bad = {
        "role": "tool",
        "tool_call_id": "c",
        "content": "Error: ask_user needs a short question for the user.",
    }
    failed_then_answered = [
        {"role": "user", "content": "Plan a trip."},
        _asked(),
        bad,
        {"role": "assistant", "content": "Here is a plan."},
        {"role": "user", "content": "More"},
        _asked(),
        bad,
        {"role": "assistant", "content": "Here is more."},
        {"role": "user", "content": "Thanks"},
    ]
    shown = [
        {"role": "user", "content": "Plan a trip."},
        {**_asked(), "content": "Let me check one thing."},
        _tool_result(),
        {"role": "user", "content": "City"},
    ]

    def streak(messages):
        return _ask_user_streak(ChatCompletionRequest(model = "m", messages = messages).messages)

    assert streak(failed_then_answered) == 0
    assert streak(shown) == 1


@pytest.mark.parametrize(
    "question",
    [
        "1. Capital of France?\n2. Capital of Japan?",
        "Capital of France?\n\nCapital of Japan?",
        "**Which language?**\n**Which framework?**",
        "Which language? (pick one)\nWhich framework?",
        "Which one?\n- Paris\n- Tokyo",
        "Before I start, tell me:\n- Your name\n- Your city",
        "Before I start:\n1. Tell me your name\n2. Where do you live?",
        "Before I start:\n- Tell me your name\n- Where do you live?",
        "Before I start:\n1. Tell me your name\n2. Tell me your city\nReady?",
        "Why " + "really " * 115 + "?",
    ],
)
def test_a_long_or_multi_part_question_is_not_shown(question):
    from core.inference.tool_loop_controller import is_tool_error
    result = tools_mod._ask_user_result({"question": question, "options": ["A", "B"]})
    assert is_tool_error(result)


@pytest.fixture
def no_question():
    yield tools_mod.set_no_question_now
    tools_mod.set_no_question_now(None)


def test_a_question_that_was_not_shown_ends_nothing(no_question):
    no_question("skipped")
    controller = ToolLoopController(tools = [ASK_USER_TOOL])
    for index in range(2):
        question = {**QUESTION, "question": f"Which {index}?"}
        call = {
            "id": str(index),
            "function": {"name": "ask_user", "arguments": json.dumps(question)},
        }
        decision = controller.prepare_call(call)
        assert decision.should_execute
        controller.record_result(decision, tools_mod._ask_user_result(question))
    assert not controller.asked_user and not controller.force_final_answer
    assert controller.active_tools() == [ASK_USER_TOOL]


@pytest.mark.parametrize("reworded", [True, False])
@pytest.mark.parametrize("works", [True, False])
def test_only_asking_without_end_runs_into_the_guard(no_question, reworded, works):
    no_question("skipped")
    terminal = {"type": "function", "function": {"name": "terminal", "parameters": {}}}
    controller = ToolLoopController(tools = [ASK_USER_TOOL, terminal])

    def run(name, arguments, result):
        call = {"function": {"name": name, "arguments": json.dumps(arguments)}}
        decision = controller.prepare_call(call)
        assert decision.should_execute
        controller.record_result(decision, result)

    asked = 0
    while asked < 30 and not controller.force_final_answer:
        question = {**QUESTION, "question": f"Which {asked if reworded else ''}?"}
        run("ask_user", question, tools_mod._ask_user_result(question))
        asked += 1
        if works:
            run("terminal", {"command": f"cat {asked}"}, f"file {asked}")
    assert asked == (30 if works else 10)


class _AskingBackend(FakeLlamaCppBackend):
    supports_tools = True
    context_length = 8192

    def generate_chat_completion_with_tools(self, **_kwargs):
        yield {"type": "content", "text": tools_mod._ask_user_result(QUESTION)}


@pytest.mark.parametrize("stream", [True, False])
def test_the_reason_reaches_the_tool_and_no_other_request(monkeypatch, stream):
    import routes.inference as route
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setattr(route, "get_llama_cpp_backend", _AskingBackend)
    monkeypatch.setattr(route, "_effective_enable_tools", lambda _payload: True)
    app = FastAPI()
    app.include_router(route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    client = TestClient(app)

    def said(**fields):
        body = {
            "model": "local-model",
            "messages": [{"role": "user", "content": "hi"}],
            "enabled_tools": ["web_search", "ask_user"],
            "stream": stream,
            **fields,
        }
        reply = client.post("/chat/completions", json = body, headers = {"X-Unsloth-Events": "1"})
        assert reply.status_code == 200, reply.text
        return reply.text

    assert "the user skipped the last one" in said(no_questions = "skipped")
    assert "the user turned off questions" in said(no_questions = "off")
    assert "Asked the user:" in said()


@pytest.mark.parametrize("why", ["skipped", "queued", "asked", "off"])
def test_the_gguf_loop_goes_on_with_the_same_tools(monkeypatch, no_question, why):
    import test_llama_cpp_tool_loop as harness

    call = harness._structured_tool_call("ask_user", QUESTION, "c1")
    answer = [harness._sse({"content": "I chose React."}), harness._done()]
    backend, payloads = harness._backend_and_payloads(monkeypatch, [call, answer])
    monkeypatch.setattr("core.inference.tools.execute_tool", _ask_result)
    no_question(why)

    events = harness._run_tool_loop(
        backend, [{"role": "user", "content": "hi"}], [ASK_USER_TOOL], max_tool_iterations = 5
    )

    assert payloads[0]["tools"] == payloads[1]["tools"]
    (result,) = [e["result"] for e in events if e.get("type") == "tool_end"]
    assert result.startswith("This question was not shown")
    assert "I chose React." in "".join(e.get("text", "") for e in events if e["type"] == "content")


@pytest.mark.parametrize("why", [None, "skipped", "queued", "off"])
def test_a_message_without_questions_sends_the_same_tools_and_tip(no_question, why):
    from models.inference import ChatCompletionRequest
    from routes.inference import _build_tool_action_nudge, _select_request_tools

    async def sent(**fields):
        payload = ChatCompletionRequest(
            model = "m",
            messages = [{"role": "user", "content": "hi"}],
            enabled_tools = ["web_search", "ask_user"],
            **fields,
        )
        tools = await _select_request_tools(payload, tools_on = True, mcp_allowed = False)
        shown = tools_mod._ask_user_result(QUESTION).startswith("Asked the user:")
        return tools, _build_tool_action_nudge(tools = tools, model_name = "m"), shown

    plain, held = asyncio.run(sent()), asyncio.run(sent(no_questions = why))
    assert plain[:2] == held[:2]
    assert plain[2] and held[2] is (why is None)


def test_the_safetensors_loop_goes_on_with_the_same_tools(no_question):
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    no_question("skipped")
    call = '<tool_call>{"name": "ask_user", "arguments": ' + json.dumps(QUESTION) + "}</tool_call>"
    turns, offered = iter([call, "I chose React."]), []

    def single_turn(_messages, active_tools = None):
        offered.append(active_tools)
        yield next(turns)

    events = list(
        run_safetensors_tool_loop(
            single_turn = single_turn,
            messages = [{"role": "user", "content": "Build me a frontend."}],
            tools = [ASK_USER_TOOL],
            execute_tool = _ask_result,
        )
    )

    assert offered == [[ASK_USER_TOOL], [ASK_USER_TOOL]]
    assert [e["text"] for e in events if e["type"] == "content"][-1] == "I chose React."


def test_the_provider_loop_goes_on_with_the_same_tools(monkeypatch, no_question):
    import test_studio_tool_loop as harness
    from core.inference import studio_tool_loop as loop_mod

    no_question("queued")
    monkeypatch.setattr(loop_mod, "execute_tool", _ask_result)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    call = {
        "index": 0,
        "id": "c1",
        "function": {"name": "ask_user", "arguments": json.dumps(QUESTION)},
    }
    asks = [harness._sse({"tool_calls": [call]}), harness._sse(finish = "tool_calls"), harness._DONE]
    transport = harness.FakeTransport(
        [asks, [harness._sse({"content": "I chose React."}), harness._DONE]]
    )

    lines = harness._run(transport, tools = [ASK_USER_TOOL])

    assert len(transport.requests) == 2
    (end,) = harness._events(lines, "tool_end")
    assert end["result"].startswith("This question was not shown")
    assert "I chose React." in harness._visible_text(lines)
