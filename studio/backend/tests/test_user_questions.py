# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import asyncio
import copy
import importlib.util
import json
import sqlite3
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.inference import user_questions as questions
from core.inference.resume_history import RESUME_INSTRUCTION, resumed_tool_results
from core.inference.tools import _last_user_text


@pytest.fixture
def store(tmp_path, monkeypatch):
    database = tmp_path / "questions.db"

    def connect():
        conn = sqlite3.connect(database)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    with connect() as conn:
        conn.execute("CREATE TABLE chat_threads (id TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO chat_threads VALUES (?)", [("chat",), ("other",)])
    monkeypatch.setitem(
        sys.modules, "storage.studio_db", types.SimpleNamespace(get_connection = connect)
    )
    return connect


def ask(wait = False):
    return {"questions": [{"question": "Which color?", "options": ["Red", "Blue"]}], "wait": wait}


@pytest.mark.parametrize("answered", [False, True])
@pytest.mark.parametrize("structured", [False, True])
def test_retrieval_queries_ignore_question_context(store, answered, structured):
    from core.inference.chat_template_helpers import last_user_text

    questions.execute(ask(), "chat")
    if answered:
        row = questions.list_questions("chat")[0]
        questions.submit_answer("chat", row["id"], "Blue", False)
    context = questions.question_context("chat")
    if structured:
        context = [
            {**message, "content": [{"type": "input_text", "text": message["content"]}]}
            for message in context
        ]
    conversation = [
        {"role": "user", "content": "Find the deployment instructions"},
        {"role": "assistant", "content": "Checking the documents"},
        {"role": "user", "content": RESUME_INSTRUCTION},
        *context,
    ]
    for query in (last_user_text, _last_user_text):
        assert query(conversation) == "Find the deployment instructions"
        # A real empty prompt must still suppress an older request.
        assert query([*conversation, {"role": "user", "content": ""}]) == ""


def test_async_custom_answer_is_persistent_and_replayable(store):
    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "Green", False)
    assert questions.list_questions("chat")[0]["answer"] == "Green"
    assert "Green" in questions.question_context("chat")[0]["content"]
    assert questions.question_context("chat") == questions.question_context("chat")


def test_first_answer_wins_and_other_chat_cannot_answer(store):
    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    with pytest.raises(LookupError):
        questions.submit_answer("other", row["id"], "Blue", False)
    questions.submit_answer("chat", row["id"], "Blue", False)
    questions.submit_answer("chat", row["id"], "Blue", False)
    with pytest.raises(ValueError):
        questions.submit_answer("chat", row["id"], "Red", False)


def test_blocking_batch_waits_for_every_question_and_skip_is_explicit(store):
    result = []
    arguments = ask(True)
    arguments["questions"].append({"question": "Why?", "options": ["Appearance", "Performance"]})
    worker = threading.Thread(target = lambda: result.append(questions.execute(arguments, "chat")))
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while len(questions.list_questions("chat")) != 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        first, second = questions.list_questions("chat")
        questions.submit_answer("chat", first["id"], "Blue", False)
        assert not result
        questions.submit_answer("chat", second["id"], "", True)
        worker.join(3)
        assert json.loads(result[0])[1]["skipped"] is True
    finally:
        # Always unblock a failing test rather than leaking a worker.
        for row in questions.list_questions("chat"):
            if row["answer"] is None:
                questions.submit_answer("chat", row["id"], "", True)
        worker.join(3)


def test_cancel_preserves_unanswered_question_and_delete_cascades(store):
    stop = threading.Event()
    stop.set()
    assert "interrupted" in questions.execute(ask(True), "chat", stop)
    assert questions.list_questions("chat")[0]["answer"] is None
    with store() as conn:
        conn.execute("DELETE FROM chat_threads WHERE id='chat'")
    assert questions.list_questions("chat") == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"questions": []},
        {"questions": [None]},
        {"questions": [{"question": "?", "options": [""]}]},
        {**ask(), "wait": "false"},
    ],
)
def test_invalid_request_does_not_create_questions(store, arguments):
    assert questions.execute(arguments, "chat").startswith("Error:")
    assert not questions.list_questions("chat")


def test_pending_question_limit_and_missing_chat(store):
    assert questions.execute(ask(), "missing").startswith("Error:")
    for _ in range(20):
        questions.execute(ask(), "chat")
    assert questions.execute(ask(), "chat").startswith("Error:")
    assert len(questions.list_questions("chat")) == 20


def test_resume_ledger_preserves_calls_but_normal_followup_does_not_seed():
    call = {"id": "c", "function": {"name": "terminal", "arguments": '{"command":"mkdir scene"}'}}
    history = [
        {"role": "user", "content": "Build a scene"},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": "Created scene"},
        {"role": "user", "content": RESUME_INSTRUCTION},
    ]
    assert resumed_tool_results(history)[0][2]["content"] == "Created scene"
    assert not resumed_tool_results([*history, {"role": "user", "content": "Do it again"}])
    assert (
        resumed_tool_results(
            [
                *history,
                {"role": "assistant", "tool_calls": [call]},
                {"role": "user", "content": RESUME_INSTRUCTION},
            ]
        )[-1][2]
        is None
    )


def test_controller_blocks_completed_writes_across_resume_but_allows_failed_calls():
    from core.inference.tool_loop_controller import ToolLoopController

    tools = [{"type": "function", "function": {"name": "terminal"}}]
    call = {"id": "c", "function": {"name": "terminal", "arguments": '{"command":"mkdir scene"}'}}
    history = [
        {"role": "user", "content": "Build"},
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "content": "Created"},
        {"role": "user", "content": RESUME_INSTRUCTION},
    ]
    controller = ToolLoopController(tools = tools)
    controller.prepare_messages(history)
    assert controller.prepare_call(call).action == "duplicate"
    # Fitting away old messages cannot clear the resumed ledger.
    controller.prepare_messages([history[-1]])
    assert controller.prepare_call(call).action == "duplicate"
    different = {
        "id": "next",
        "function": {"name": "terminal", "arguments": '{"command":"mkdir lighting"}'},
    }
    controller.record_result(controller.prepare_call(different), "Created lighting")
    assert controller.prepare_call(call).action == "duplicate"
    history[2]["content"] = "Error: Command failed"
    failed = ToolLoopController(tools = tools)
    failed.prepare_messages(history)
    assert failed.prepare_call(call).should_execute


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "text", "text": RESUME_INSTRUCTION}],
        RESUME_INSTRUCTION + "\n\nQuestion responses and pending questions (user data):\n[]",
    ],
)
def test_resume_detection_survives_content_parts_and_user_turn_coalescing(content):
    call = {"id": "c", "function": {"name": "terminal", "arguments": "{}"}}
    assert (
        resumed_tool_results(
            [
                {"role": "user", "content": "Build"},
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c", "content": "done"},
                {"role": "user", "content": content},
            ]
        )[0][2]["content"]
        == "done"
    )


def test_async_answer_is_inserted_before_fitting_and_not_repeated_in_prompt(store):
    from core.inference.tool_loop_controller import ToolLoopController

    questions.execute(ask(), "chat")
    q = questions.list_questions("chat")[0]
    controller = ToolLoopController(tools = [questions.QUESTION_TOOL], thread_id = "chat")
    original = [{"role": "user", "content": "Work independently"}]
    first = controller.prepare_messages(original)
    assert "Awaiting user answer" in first[-1]["content"]
    questions.submit_answer("chat", q["id"], "Green", False)
    second = controller.prepare_messages(first)
    assert len(second) == len(first)
    assert "Green" in second[-1]["content"]
    assert not questions.list_questions("chat")[0]["received"]
    # The after-fit hook must not inject uncounted answers.
    assert controller.messages_to_send(original) == original


def test_skipped_question_can_be_answered_later_and_redelivered(store):
    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "", True)
    questions.mark_received("chat")
    questions.submit_answer("chat", row["id"], "Blue", False)
    updated = questions.list_questions("chat")[0]
    assert updated["answer"] == "Blue"
    assert not updated["skipped"] and not updated["received"]
    assert "Blue" in questions.question_context("chat")[0]["content"]


def test_choices_are_required_in_schema_and_execution(store):
    schema = questions.QUESTION_TOOL["function"]["parameters"]["properties"]["questions"]["items"]
    assert "options" in schema["required"]
    assert questions.execute({"questions": [{"question": "Which engine?"}]}, "chat").startswith(
        "Error:"
    )
    assert not questions.list_questions("chat")


def test_batch_submission_is_complete_and_atomic(store):
    args = ask()
    args["questions"] *= 2
    questions.execute(args, "chat")
    rows = questions.list_questions("chat")
    answers = [{"id": q["id"], "answer": "Blue", "skipped": False} for q in rows]
    with pytest.raises(ValueError):
        questions.submit_batch("chat", rows[0]["batch_id"], answers[:1])
    assert all(q["answer"] is None for q in questions.list_questions("chat"))
    questions.submit_batch("chat", rows[0]["batch_id"], answers)
    assert all(q["answer"] == "Blue" for q in questions.list_questions("chat"))


def test_batch_conflict_rolls_back_earlier_answers(store):
    args = ask()
    args["questions"] *= 2
    questions.execute(args, "chat")
    rows = questions.list_questions("chat")
    questions.submit_answer("chat", rows[1]["id"], "Red", False)
    answers = [{"id": q["id"], "answer": "Blue", "skipped": False} for q in rows]
    with pytest.raises(ValueError):
        questions.submit_batch("chat", rows[0]["batch_id"], answers)
    assert questions.list_questions("chat")[0]["answer"] is None


def test_delivered_answers_are_not_resent_on_normal_turns_but_can_be_recovered(store):
    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "Blue", False)
    context = questions.question_context("chat")
    assert "Blue" in context[0]["content"]
    questions.mark_received("chat", questions.context_answer_ids(context))
    assert questions.question_context("chat") == []
    assert "Blue" in questions.question_context("chat", recover = True)[0]["content"]


def test_acknowledging_snapshot_does_not_consume_a_later_answer(store):
    questions.execute(ask(), "chat")
    first = questions.list_questions("chat")[0]
    questions.submit_answer("chat", first["id"], "Blue", False)
    context = questions.question_context("chat")
    questions.execute(ask(), "chat")
    second = questions.list_questions("chat")[-1]
    questions.submit_answer("chat", second["id"], "Red", False)
    questions.mark_received("chat", questions.context_answer_ids(context))
    fresh = questions.question_context("chat")[0]["content"]
    assert "Red" in fresh and "Blue" not in fresh


def test_refresh_keeps_already_received_answers_while_other_questions_are_pending(store):
    from core.inference.tool_loop_controller import ToolLoopController

    questions.execute(ask(), "chat")
    questions.execute(ask(), "chat")
    first, second = questions.list_questions("chat")
    questions.submit_answer("chat", first["id"], "Blue", False)
    context = questions.question_context("chat")
    questions.mark_received("chat", questions.context_answer_ids(context))
    controller = ToolLoopController(tools = [questions.QUESTION_TOOL], thread_id = "chat")
    original = [{"role": "user", "content": "Work"}, *context]
    refreshed = controller.prepare_messages(original)
    assert len(refreshed) == 2
    assert "Blue" in refreshed[-1]["content"]
    assert "Awaiting user answer" in refreshed[-1]["content"]
    questions.submit_answer("chat", second["id"], "Red", False)
    refreshed = controller.prepare_messages(refreshed)
    entries = json.loads(refreshed[-1]["content"].split("\n", 1)[1])
    assert {entry["id"]: entry["answer"] for entry in entries} == {
        first["id"]: "Blue",
        second["id"]: "Red",
    }


@pytest.mark.parametrize(
    "command",
    [
        "cat scene.txt",
        'cat "scene.txt"',
        "cat 'scene file.txt'",
        r"cat scene\ file.txt",
        'head -n 5 "scene file.txt"',
    ],
)
def test_resume_reads_are_invalidated_but_writes_remain_protected(command):
    from core.inference.tool_loop_controller import ToolLoopController

    def call(id, command):
        return {
            "id": id,
            "function": {"name": "terminal", "arguments": json.dumps({"command": command})},
        }

    write = call("write", "mkdir scene")
    read = call("read", command)
    history = [
        {"role": "user", "content": "Build"},
        {"role": "assistant", "tool_calls": [write]},
        {"role": "tool", "tool_call_id": "write", "content": "Created"},
        {"role": "assistant", "tool_calls": [read]},
        {"role": "tool", "tool_call_id": "read", "content": "Old contents"},
        {"role": "user", "content": RESUME_INSTRUCTION},
    ]
    controller = ToolLoopController(tools = [{"type": "function", "function": {"name": "terminal"}}])
    controller.prepare_messages(history)
    assert controller.prepare_call(read).action == "duplicate"
    edit = call("edit", "echo updated > scene.txt")
    controller.record_result(controller.prepare_call(edit), "Updated")
    assert controller.prepare_call(read).should_execute
    assert controller.prepare_call(write).action == "duplicate"


def test_question_refresh_preserves_native_assistant_prefill(store):
    from core.inference.tool_loop_controller import ToolLoopController

    questions.execute(ask(), "chat")
    controller = ToolLoopController(tools = [questions.QUESTION_TOOL], thread_id = "chat")
    prefill = {"role": "assistant", "content": "The answer begins"}
    history = [{"role": "user", "content": "Continue"}, prefill]
    refreshed = controller.prepare_messages(history)
    assert refreshed[-1] == prefill
    assert "Awaiting user answer" in refreshed[-2]["content"]
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "Blue", False)
    refreshed = controller.prepare_messages(refreshed)
    assert refreshed[-1] == prefill
    assert "Blue" in refreshed[-2]["content"]


def test_resume_capacity_endpoint_recovers_received_answers(store):
    # Load only this router: routes.__init__ imports unrelated training routes whose
    # storage API is deliberately absent from this test's small SQLite stub.
    path = Path(__file__).resolve().parents[1] / "routes" / "user_questions.py"
    spec = importlib.util.spec_from_file_location("_test_user_questions_route", path)
    route = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(route)
    get_questions = route.questions

    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    answer = "x" * 8000
    questions.submit_answer("chat", row["id"], answer, False)
    questions.mark_received("chat", [row["id"]])
    assert not get_questions(thread_id = "chat", _subject = "test")["context"]
    preview = get_questions(thread_id = "chat", _subject = "test", recover = True)["context"]
    assert preview == questions.question_context("chat", recover = True)
    assert answer in preview[0]["content"]


def _request_context_injector():
    """Execute the real request-context branch without loading the inference engines."""
    source = Path(__file__).resolve().parents[1] / "routes" / "inference.py"
    tree = ast.parse(source.read_text(encoding = "utf-8"))
    request = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "produce_openai_chat_completions"
    )
    assert any(ast.unparse(item) == "preserve_question_answers" for item in request.decorator_list)
    branch = next(
        node
        for node in request.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "_ui_events and payload.thread_id"
    )
    wrapper = ast.parse("async def inject(payload):\n    pass\n")
    wrapper.body[0].body = [
        copy.deepcopy(branch),
        ast.Return(value = ast.Name(id = "payload", ctx = ast.Load())),
    ]

    class Message:
        def __init__(self, **values):
            self.__dict__.update(values)

        def model_dump(self):
            return vars(self)

    scope = {
        "_ui_events": True,
        "asyncio": asyncio,
        "ChatMessage": Message,
        "_continue_final_message": lambda payload, **kwargs: payload.continue_final_message,
    }
    exec(compile(ast.fix_missing_locations(wrapper), str(source), "exec"), scope)
    return scope["inject"], Message


@pytest.mark.parametrize("continuing", [False, True])
def test_request_recovers_delivered_answers_only_for_explicit_continuation(store, continuing):
    inject, Message = _request_context_injector()
    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "Blue", False)
    questions.mark_received("chat", [row["id"]])
    payload = types.SimpleNamespace(
        thread_id = "chat",
        continue_final_message = continuing,
        messages = [
            Message(role = "user", content = "Original request"),
            Message(role = "assistant", content = "Partial"),
        ],
    )
    result = asyncio.run(inject(payload))
    assert any("Blue" in message.content for message in result.messages) is continuing
    assert result.messages[-1].role == "assistant"


def test_request_validation_after_context_injection_does_not_consume_answers(store):
    from core.inference.question_delivery import preserve_question_answers

    inject, Message = _request_context_injector()
    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "Blue", False)
    payload = types.SimpleNamespace(
        thread_id = "chat",
        continue_final_message = False,
        messages = [Message(role = "user", content = "Request")],
    )

    @preserve_question_answers
    async def invalid_request():
        await inject(payload)
        raise ValueError("Selected model is unavailable")

    with pytest.raises(ValueError, match = "unavailable"):
        asyncio.run(invalid_request())
    assert "Blue" in payload.messages[-1].content
    assert "Blue" in questions.question_context("chat")[0]["content"]
    assert not questions.list_questions("chat")[0]["received"]


@pytest.mark.parametrize(
    "failure",
    [
        "validation",
        "exception",
        "sse",
        "partial_sse",
        "disconnect",
        "cancel",
        "json",
        "http",
        "finish_error",
    ],
)
def test_failed_inference_keeps_answers_available(store, failure):
    from core.inference.question_delivery import preserve_question_answers
    from core.inference.tool_loop_controller import ToolLoopController
    from starlette.responses import JSONResponse, StreamingResponse

    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "Blue", False)

    @preserve_question_answers
    async def generate():
        controller = ToolLoopController(tools = [questions.QUESTION_TOOL], thread_id = "chat")
        controller.prepare_messages([{"role": "user", "content": "Continue"}])
        if failure == "validation":
            raise ValueError("Invalid model")
        if failure in ("json", "http"):
            return JSONResponse(
                {"error": {"message": "Provider failed"}},
                status_code = 503 if failure == "http" else 200,
            )
        if failure == "finish_error":
            return JSONResponse({"choices": [{"finish_reason": "error"}]})

        async def stream():
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            if failure == "exception":
                raise RuntimeError("Provider unavailable")
            if failure in ("partial_sse", "disconnect"):
                yield 'data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n'
            if failure == "disconnect":
                return
            yield 'data: {"error":{"message":"Provider failed"}}\n\n'
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream())

    async def run():
        try:
            response = await generate()
            if hasattr(response, "body_iterator"):
                async for _ in response.body_iterator:
                    if failure == "cancel":
                        await response.body_iterator.aclose()
                        break
        except (ValueError, RuntimeError):
            pass

    asyncio.run(run())
    assert not questions.list_questions("chat")[0]["received"]
    assert "Blue" in questions.question_context("chat")[0]["content"]


@pytest.mark.parametrize("streaming", [False, True, "iterable"])
def test_successful_inference_acknowledges_only_its_own_answers(store, streaming):
    from core.inference.question_delivery import preserve_question_answers
    from core.inference.tool_loop_controller import ToolLoopController
    from starlette.responses import JSONResponse, StreamingResponse

    for thread in ("chat", "other"):
        questions.execute(ask(), thread)
        row = questions.list_questions(thread)[0]
        questions.submit_answer(thread, row["id"], "Blue", False)

    @preserve_question_answers
    async def generate():
        controller = ToolLoopController(tools = [questions.QUESTION_TOOL], thread_id = "chat")

        async def stream():
            # Inference engines prepare prompts in account-context worker threads.
            await asyncio.to_thread(
                controller.prepare_messages, [{"role": "user", "content": "Go"}]
            )
            assert not questions.list_questions("chat")[0]["received"]
            frame = 'data: {"choices":[{"delta":{"content":"Bleu é"},"finish_reason":"stop"}]}\r\n\r\ndata: [DONE]\r\n\r\n'.encode()
            for byte in frame:
                yield bytes([byte])

        if streaming:

            class Source:
                def __aiter__(self):
                    return stream()

            return StreamingResponse(Source() if streaming == "iterable" else stream())
        controller.prepare_messages([{"role": "user", "content": "Go"}])
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "Blue"}}]})

    async def run():
        response = await generate()
        if streaming:
            async for _ in response.body_iterator:
                pass

    asyncio.run(run())
    assert questions.list_questions("chat")[0]["received"]
    assert not questions.question_context("chat")
    assert not questions.list_questions("other")[0]["received"]


@pytest.mark.parametrize(
    "command",
    [
        'cat "$(touch scene.txt)"',
        'cat "scene.txt" > other.txt',
        "cat scene.txt; touch other.txt",
        "cat `touch scene.txt`",
        'cat "unterminated',
    ],
)
def test_resumed_shell_effects_stay_protected_after_edits(command):
    from core.inference.tool_loop_controller import _resumed_read_key
    assert not _resumed_read_key("terminal:" + json.dumps({"command": command}))


@pytest.fixture(scope = "module")
def initial_catalog_selector():
    from core.inference.tools import ALL_TOOLS

    source = Path(__file__).resolve().parents[1] / "routes" / "inference.py"
    tree = ast.parse(source.read_text(encoding = "utf-8"))
    request = next(
        n
        for n in tree.body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "_select_request_tools"
    )
    start = next(
        i
        for i, n in enumerate(request.body)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "not tools_on"
    )
    wrapper = ast.parse("async def select(payload, tools_on, ui_events):\n    pass\n")
    wrapper.body[0].body = copy.deepcopy(request.body[start : start + 2]) + [
        ast.Return(ast.Name("tools", ast.Load()))
    ]
    scope = {"ALL_TOOLS": ALL_TOOLS}
    exec(compile(ast.fix_missing_locations(wrapper), str(source), "exec"), scope)
    return scope["select"]


@pytest.mark.parametrize("policy", [None, True, False])
@pytest.mark.parametrize(
    "enabled", [None, ["request_user_input"], ["web_search"], ["web_search", "request_user_input"]]
)
@pytest.mark.parametrize("ui", [True, False])
@pytest.mark.parametrize("saved", [True, False])
def test_initial_catalog_preserves_forced_tools_and_requires_question_opt_in(
    policy, enabled, ui, saved, initial_catalog_selector
):
    """Execute the actual catalog-selection and client-capability branches."""
    from core.inference.tools import ALL_TOOLS
    from state.tool_policy import set_tool_policy, reset_tool_policy

    payload = types.SimpleNamespace(enabled_tools = enabled, thread_id = "chat" if saved else None)
    try:
        set_tool_policy(policy)
        tools = asyncio.run(initial_catalog_selector(payload, policy is not False, ui))
    finally:
        reset_tool_policy()
    names = {t["function"]["name"] for t in tools}
    defaults = {t["function"]["name"] for t in ALL_TOOLS} - {"request_user_input"}
    expected = (
        set()
        if policy is False
        else (
            defaults
            if enabled is None or (policy is True and enabled == ["request_user_input"])
            else set(enabled) - {"request_user_input"}
        )
    )
    if policy is not False and ui and saved and "request_user_input" in (enabled or []):
        expected.add("request_user_input")
    assert names == expected


@pytest.mark.parametrize("when", ["before_stage", "after_stage"])
def test_changed_answer_is_not_acknowledged_by_an_older_snapshot(store, when):
    from core.inference.question_delivery import preserve_question_answers, stage_received
    from starlette.responses import StreamingResponse

    questions.execute(ask(), "chat")
    row = questions.list_questions("chat")[0]
    questions.submit_answer("chat", row["id"], "", True)

    @preserve_question_answers
    async def generate():
        snapshot = questions.question_context("chat")
        if when == "before_stage":
            questions.submit_answer("chat", row["id"], "Green", False)
        stage_received("chat", questions.context_answer_versions(snapshot))

        async def stream():
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            if when == "after_stage":
                questions.submit_answer("chat", row["id"], "Green", False)
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream())

    async def run():
        response = await generate()
        async for _ in response.body_iterator:
            pass

    asyncio.run(run())
    assert not questions.list_questions("chat")[0]["received"]
    assert "Green" in questions.question_context("chat")[0]["content"]
