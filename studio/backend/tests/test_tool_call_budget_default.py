# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import os
import sys
from pathlib import Path

import pytest
from core.inference import tool_loop_controller
from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE
from core.inference.tool_loop_controller import RagSearchProgress, ToolLoopController
from models.inference import ChatCompletionRequest
from state.tool_approvals import (
    DECISION_ANSWERED,
    DECISION_CANCELLED,
    DECISION_EXPIRED,
    DECISION_REFUSED,
    DECISION_UNATTENDED,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_rag_search_budget as rag  # noqa: E402
from test_length_truncated_reasoning_continuation import (  # noqa: E402
    _WEB_SEARCH_TOOL,
    _done,
    _make_backend,
    _sse,
    _tool_call_sse,
)

BACKEND = Path(__file__).resolve().parents[1]
BUDGET_NAMES = {"max_tool_iterations", "max_tool_calls_per_message", "max_calls"}


def test_request_default_is_no_limit():
    assert DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE == 9999
    request = ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}])
    assert request.max_tool_calls_per_message == 9999


def _literal_budgets(path: Path) -> list[str]:
    """Integer literals used as a tool budget: defaults, keyword arguments, else fallbacks."""
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args.args + node.args.kwonlyargs
            defaults = [None] * (len(node.args.args) - len(node.args.defaults)) + list(
                node.args.defaults
            )
            defaults += node.args.kw_defaults
            for arg, default in zip(args, defaults):
                if (
                    arg.arg in BUDGET_NAMES
                    and isinstance(default, ast.Constant)
                    and isinstance(default.value, int)
                ):
                    found.append(f"{path.name}:{node.lineno} def {arg.arg} = {default.value}")
        elif isinstance(node, ast.keyword) and node.arg in BUDGET_NAMES:
            value = node.value
            if isinstance(value, ast.IfExp):
                value = value.orelse
            if (
                isinstance(value, ast.Constant)
                and isinstance(value.value, int)
                and value.value not in (0,)
            ):
                found.append(f"{path.name}:{node.value.lineno} {node.arg}= {value.value}")
    return found


def test_no_tool_loop_hard_codes_its_own_default():
    sources = [
        BACKEND / "models" / "inference.py",
        BACKEND / "routes" / "inference.py",
        BACKEND / "routes" / "managed_engine_chat.py",
        *(
            BACKEND / "core" / "inference" / name
            for name in (
                "inference.py",
                "llama_cpp.py",
                "orchestrator.py",
                "safetensors_agentic.py",
            )
        ),
    ]
    offenders = [hit for path in sources for hit in _literal_budgets(path)]
    assert offenders == []


def _run_with_the_default(
    monkeypatch,
    calls,
    result = "Page {}",
):
    from core.inference import tools

    streams = [[_tool_call_sse(call), _done()] for call in calls]
    streams += [[_sse({"content": "All of them are read."}), _done()] for _ in range(2)]
    payloads = []
    monkeypatch.setattr(
        tools, "execute_tool", lambda _name, arguments, **_: result.format(arguments["query"])
    )
    backend = _make_backend(monkeypatch, streams, payloads)
    # No server to ask: on Windows each refused connection takes two seconds.
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_args, **_kwargs: 100)
    events = backend.generate_chat_completion_with_tools(
        messages = [{"role": "user", "content": "Read every page"}], tools = [_WEB_SEARCH_TOOL]
    )
    return payloads, [event["text"] for event in events if event.get("type") == "content"]


def test_a_long_run_is_not_told_to_stop(monkeypatch):
    payloads, shown = _run_with_the_default(monkeypatch, range(120))
    assert len(payloads) == 121 and shown[-1] == "All of them are read."
    assert "used all available tool calls" not in str(payloads[-1]["messages"])


def test_a_run_that_only_repeats_itself_still_ends(monkeypatch):
    payloads, _ = _run_with_the_default(monkeypatch, [7] * 120)
    assert len(payloads) < 10


@pytest.mark.parametrize("calls", [[7] * 120, [7, 8] * 60, [7, 7, 7, 8] * 30])
def test_a_run_that_only_fails_the_same_way_still_ends(monkeypatch, calls):
    payloads, _ = _run_with_the_default(monkeypatch, calls, "Error: no connection for {}")
    assert len(payloads) < 25 and payloads[-1].get("tool_choice") in (None, "none")


def test_a_run_that_rewords_a_call_with_the_same_error_ends(monkeypatch):
    payloads, _ = _run_with_the_default(monkeypatch, range(120), "Error: invalid filter.")
    assert 30 < len(payloads) < 40 and payloads[-1].get("tool_choice") in (None, "none")


def _refused(
    controller,
    reason,
    calls = 1,
):
    controller.begin_batch()
    for _ in range(calls):
        controller.record_refusal(reason)


@pytest.mark.parametrize("reason", [DECISION_UNATTENDED, DECISION_REFUSED])
def test_ten_refusals_in_a_row_without_a_question_end_a_run(reason):
    controller = ToolLoopController(tools = None)
    for i in range(30):
        _refused(controller, reason)
        if i % 9 == 8:
            call = {
                "id": f"c{i}",
                "function": {"name": "web_search", "arguments": {"query": f"{i}"}},
            }
            controller.record_result(controller.prepare_call(call), f"page {i}")
    # Something new restarts the count; ten calls at once are one round.
    _refused(controller, reason, calls = 10)
    assert not controller.force_final_answer
    for _ in range(6):
        _refused(controller, reason)
    assert controller.force_final_answer


@pytest.mark.parametrize("refused_first", [True, False])
def test_something_new_beside_the_tenth_refusal_starts_the_count_again(refused_first):
    controller = ToolLoopController(tools = None)
    for _ in range(9):
        _refused(controller, DECISION_UNATTENDED)
    call = {"id": "c", "function": {"name": "web_search", "arguments": {"query": "q"}}}
    controller.begin_batch()
    steps = [
        lambda: controller.record_refusal(DECISION_UNATTENDED),
        lambda: controller.record_result(controller.prepare_call(call), "page"),
    ]
    for step in steps if refused_first else reversed(steps):
        step()
    assert not controller.force_final_answer
    for _ in range(10):
        _refused(controller, DECISION_UNATTENDED)
    assert controller.force_final_answer
    # Only something new in the same reply as the refusal lifts the end.
    controller.begin_batch()
    call["function"]["arguments"] = {"query": "other"}
    controller.record_result(controller.prepare_call(call), "another page")
    assert controller.force_final_answer


@pytest.mark.parametrize("reason", [DECISION_ANSWERED, DECISION_EXPIRED, DECISION_CANCELLED, None])
def test_an_approval_somebody_was_asked_for_is_not_counted(reason):
    controller = ToolLoopController(tools = None)
    for _ in range(30):
        _refused(controller, reason)
    assert not controller.force_final_answer and not controller.refused_unasked


@pytest.mark.parametrize("reason", [DECISION_ANSWERED, DECISION_EXPIRED])
def test_the_same_call_declined_ten_times_ends_a_run(reason):
    controller = ToolLoopController(tools = None)
    for i in range(9):
        controller.record_refusal(reason, "terminal:same")
        for n in range(3):
            controller.record_refusal(reason, f"terminal:{i}-{n}")
    assert not controller.force_final_answer
    controller.record_refusal(reason, "terminal:same")
    assert controller.force_final_answer


def test_a_declined_call_that_is_allowed_starts_its_count_again():
    controller = ToolLoopController(tools = None)
    call = {"id": "c", "function": {"name": "terminal", "arguments": {"command": "make"}}}
    decision = controller.prepare_call(call)
    for _ in range(3):
        for _ in range(9):
            controller.record_refusal(DECISION_ANSWERED, decision.key)
        controller.record_result(decision, "built")
    assert not controller.force_final_answer


def test_one_refused_call_does_not_end_an_unattended_run_that_goes_on_working():
    controller = ToolLoopController(tools = None)
    for i in range(30):
        controller.begin_batch()
        controller.record_refusal(DECISION_UNATTENDED, "terminal:same")
        call = {"id": f"c{i}", "function": {"name": "web_search", "arguments": {"query": f"{i}"}}}
        controller.record_result(controller.prepare_call(call), f"page {i}")
    assert not controller.force_final_answer


def test_an_error_now_and_then_does_not_end_a_run():
    controller = ToolLoopController(tools = None)
    for i in range(90):
        result = f"page {i}" if i % 20 == 19 else "Error: HTTP 404"
        call = {"id": f"c{i}", "function": {"name": "web_search", "arguments": {"url": f"u{i}"}}}
        controller.record_result(controller.prepare_call(call), result)
    assert not controller.force_final_answer


def test_a_success_that_shows_nothing_new_does_not_restart_the_count():
    controller = ToolLoopController(tools = None)
    for i in range(80):
        name, arguments, result = (
            ("mcp__x__list", {}, "no items")
            if i % 2
            else ("mcp__x__create", {"title": f"t{i}"}, "Error: permission denied")
        )
        call = {"id": f"c{i}", "function": {"name": name, "arguments": arguments}}
        controller.record_result(controller.prepare_call(call), result)
    assert controller.force_final_answer


def test_failures_that_differ_and_polls_that_wait_do_not_end_a_run(monkeypatch):
    payloads, _ = _run_with_the_default(monkeypatch, range(120), "Error: no connection for {}")
    assert len(payloads) == 121
    monkeypatch.setattr(tool_loop_controller, "_WAITED_S", 0)
    payloads, _ = _run_with_the_default(monkeypatch, [7] * 120, "Error: no connection for {}")
    assert len(payloads) == 121


@pytest.mark.parametrize("run", [rag._gguf, rag._safetensors])
@pytest.mark.parametrize(
    "first_chunk, searches",
    [
        (lambda n: n * 5, 20),
        (lambda n: n // 9 * 5, 20),
        (lambda n: 0, 13),
        (lambda n: None, 12),
    ],
    ids = ["all new", "new now and then", "the same passages", "no passage"],
)
def test_a_run_that_only_rewords_a_search_still_ends(monkeypatch, run, first_chunk, searches):
    monkeypatch.setattr(rag, "WANTED", 20)
    # A slow search is not a poll.
    monkeypatch.setattr(tool_loop_controller, "_WAITED_S", 0)
    ran, _, _ = rag._search(monkeypatch, run, first_chunk)
    assert len(ran) == searches


def test_other_work_between_searches_that_find_nothing_keeps_a_run_going():
    progress, controller = RagSearchProgress(), ToolLoopController(tools = None)
    for i in range(40):
        name, result = (
            ("terminal", f"built {i}") if i % 8 == 7 else (rag.SEARCH, "No matching chunks.")
        )
        call = {"id": f"c{i}", "function": {"name": name, "arguments": {"query": f"q {i}"}}}
        controller.record_result(controller.prepare_call(call), progress.annotate(name, result))
    assert not controller.force_final_answer


def test_a_run_that_repeats_one_failing_script_ends(tmp_path):
    from core.inference import tools

    controller, results = ToolLoopController(tools = None), []
    code = "open('no-such-file.txt').read()"
    for i in range(12):
        call = {"id": f"c{i}", "function": {"name": "python", "arguments": {"code": code}}}
        decision = controller.prepare_call(call)
        if controller.force_final_answer:
            break
        results.append(tools.execute_tool("python", decision.arguments, session_id = "one-failure"))
        controller.record_result(decision, results[-1])
    # The traceback names the script, which has to be called the same each time.
    assert "FileNotFoundError" in results[0] and "studio_exec_" in results[0]
    assert set(results) == {results[0]} and len(results) == 11


@pytest.mark.parametrize("folders", [("one", "one"), ("one", "two")])
def test_two_equal_scripts_at_once_get_two_names(tmp_path, monkeypatch, folders):
    from core.inference import tools

    monkeypatch.setattr(tools, "_active_scratch", set())
    names = []
    for folder in folders:
        (tmp_path / folder).mkdir(exist_ok = True)
        handle, path = tools._open_script("print(1)", str(tmp_path / folder), "studio_exec_", ".py")
        os.close(handle)
        names.append(Path(path).name)
    # One call ending must not unlist the other's script, even in another chat's folder.
    assert tools._active_scratch == set(names) and len(set(names)) == 2
    assert all(name.startswith("studio_exec_") for name in names)
