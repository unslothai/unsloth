# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference.api_monitor import ApiMonitor, override_claim_scope
import routes.inference as inference_route
from .llama_backend_double import FakeLlamaCppBackend


def test_a_tool_run_that_stops_before_its_final_frame_still_reports_every_pass(monkeypatch):
    class _Backend(FakeLlamaCppBackend):
        supports_tools = True
        context_length = 8192
        base_url = "http://token-limit-tool-passes"
        effective_parallel_slots = 2

        def count_chat_tokens(self, *args, **kwargs):
            return 20

        def _request_reasoning_kwargs(self, *args, **kwargs):
            return {}

        def generate_chat_completion_with_tools(self, **kwargs):
            yield {"type": "context_usage", "prompt_tokens": 900, "completion_tokens": 100}
            yield {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_1",
                "arguments": {"query": "x"},
                "awaiting_confirmation": True,
            }
            yield {
                "type": "context_usage",
                "prompt_tokens": 1100,
                "completion_tokens": 200,
                "context_tokens": 1300,
            }
            # Stopped at the approval wait: no final metadata frame ever arrives.

    monitor = ApiMonitor()
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: _Backend())
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: True)

    async def _select(payload, **_kwargs):
        return [{"type": "function", "function": {"name": "web_search"}}]

    monkeypatch.setattr(inference_route, "_select_request_tools", _select)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    response = TestClient(app).post(
        "/chat/completions",
        json = {
            "messages": [{"role": "user", "content": "search it"}],
            "stream": True,
            "enable_tools": True,
        },
        headers = {"X-Unsloth-Events": "1"},
    )
    assert response.status_code == 200, response.text
    [entry] = monitor.snapshot()
    # The final frame would report the last prompt plus both passes' completions.
    assert (entry["prompt_tokens"], entry["completion_tokens"], entry["total_tokens"]) == (
        1100,
        300,
        1400,
    )


def _usage(
    prompt = None,
    completion = None,
    total = None,
    **extra,
):
    return (
        "usage",
        {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total, **extra},
    )


@pytest.mark.parametrize(
    # Session (UI) and API-key requests are both charged by their receipt.
    "session, prompt, steps, status, expected",
    [
        # Stopped before any usage report: estimate both sides from text length.
        (True, 400, [("reply", 80)], "cancelled", (100, 20, 120)),
        (False, 40, [("reply", 40)], "cancelled", (10, 10, 20)),
        # The display buffer is capped; the estimate is not.
        (True, 0, [("reply", 12_000)] * 4, "cancelled", (0, 12_000, 12_000)),
        # Generated text the reply buffer never shows still counts.
        (True, 0, [("reasoning", 400)], "cancelled", (0, 100, 100)),
        # OpenRouter's thought in reasoning_details, counted once beside its `reasoning` alias.
        (False, 0, [("reasoning_details", 400)], "cancelled", (0, 100, 100)),
        # vLLM streams the thought as `reasoning`.
        (True, 0, [("reasoning_alias", 400)], "cancelled", (0, 100, 100)),
        (True, 0, [("hidden", 400)], "cancelled", (0, 100, 100)),
        (False, 0, [("message_reasoning", 400)], "completed", (0, 100, 100)),
        # Calls past the preview's call cap are still generated output.
        (False, 0, [("tool_call", (i, 40)) for i in range(70)], "cancelled", (0, 700, 700)),
        # Whole-response calls: the preview trims arguments to 500 characters, the estimate does not.
        (False, 0, [("message_tool_call", 3986)], "completed", (0, 1000, 1000)),
        # A call beside visible text: 4 text characters plus the whole call.
        (False, 0, [("message_text_and_tool_call", 3986)], "completed", (0, 1001, 1001)),
        (False, 0, [("anthropic_tool_use", 3986)], "completed", (0, 1000, 1000)),
        # A stop during thinking returns only thinking blocks: they are generated output.
        (False, 0, [("anthropic_thinking", 400)], "cancelled", (0, 100, 100)),
        # A stopped whole response's usage covers all of its output.
        (False, 0, [("whole_response", 400)], "cancelled", (900, 100, 1000)),
        # A tool loop's earlier passes reported after a later one was interrupted mid-stream.
        (
            True,
            0,
            [("reply", 40), ("reply", 400), _usage(90, 10, 100, reported_chars = 40)],
            "cancelled",
            (90, 110, 200),
        ),
        # An adapter's all-zero placeholder (no stats yet) is not a report.
        (
            False,
            0,
            [
                ("reply", 400),
                ("route_usage", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
            ],
            "cancelled",
            (0, 100, 100),
        ),
        (False, 0, [_usage(10), ("thinking", 400)], "cancelled", (10, 100, 110)),
        (False, 0, [("tool_args", 4000)], "cancelled", (0, 1000, 1000)),
        (False, 0, [("tool_args", 4000), ("flush", 0)], "cancelled", (0, 1000, 1000)),
        # Anthropic reports input at message_start: keep it, estimate the missing output.
        (False, 4000, [_usage(10), ("reply", 400)], "cancelled", (10, 100, 110)),
        # Only output after the last report is added; a finished stream's report stands.
        (
            False,
            0,
            [("reply", 40), _usage(90, 10, 100), ("reply", 400)],
            "cancelled",
            (90, 110, 200),
        ),
        (False, 0, [("reply", 400), _usage(90, 7, 97)], "completed", (90, 7, 97)),
        # A reported zero is real (max_tokens 0 scoring), not missing usage.
        (
            False,
            4,
            [
                ("reply", 17),
                ("route_usage", {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}),
            ],
            "completed",
            (1, 0, 1),
        ),
    ],
)
def test_a_receipt_settles_reported_and_estimated_usage(
    monkeypatch, session, prompt, steps, status, expected
):
    receipts = []
    monitor = ApiMonitor()
    monitor.set_terminal_callback(receipts.append)
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    entry = monitor.start(
        endpoint = "/v1/chat/completions",
        method = "POST",
        model = "m",
        prompt = "p" * prompt,
        subject = "owner",
        via_api_key = not session,
    )
    for kind, value in steps:
        if kind == "reply":
            monitor.append_reply(entry, "r" * value)
        elif kind == "usage":
            monitor.set_usage(entry, **value)
        elif kind == "route_usage":
            inference_route._monitor_usage(entry, value)
        elif kind == "hidden":
            monitor.count_output(entry, value)
        elif kind == "whole_response":
            message = {"role": "assistant", "content": "r" * value}
            usage = {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}
            inference_route._monitor_openai_chunk(
                entry, {"choices": [{"index": 0, "message": message}], "usage": usage}
            )
        elif kind == "message_reasoning":
            message = {"role": "assistant", "content": "", "reasoning_content": "t" * value}
            inference_route._monitor_openai_chunk(
                entry, {"choices": [{"index": 0, "message": message}]}
            )
        elif kind in ("message_tool_call", "message_text_and_tool_call"):
            call = {"id": "c", "function": {"name": "f", "arguments": "a" * value}}
            content = "hell" if kind == "message_text_and_tool_call" else None
            message = {"role": "assistant", "content": content, "tool_calls": [call]}
            inference_route._monitor_openai_chunk(
                entry, {"choices": [{"index": 0, "message": message}]}
            )
        elif kind in ("anthropic_tool_use", "anthropic_thinking"):
            if kind == "anthropic_thinking":
                block = {"type": "thinking", "thinking": "t" * value, "signature": ""}
            else:
                block = {"type": "tool_use", "id": "t", "name": "f", "input": "a" * value}
            response = SimpleNamespace(body = json.dumps({"content": [block]}).encode())
            inference_route._monitor_anthropic_json_response(response, entry)
        elif kind == "tool_call":
            index, chars = value
            monitor.accumulate_openai_tool_call(
                entry,
                choice_index = 0,
                tool_index = index,
                call_id = f"c{index}",
                name_fragment = None,
                arguments_fragment = "a" * chars,
            )
        elif kind == "reasoning_details":
            thought = "t" * value
            delta = {
                "reasoning": thought,
                "reasoning_details": [{"type": "reasoning.text", "text": thought}],
            }
            inference_route._monitor_openai_chunk(
                entry, {"choices": [{"index": 0, "delta": delta}]}, None, streaming = True
            )
        elif kind in ("reasoning", "reasoning_alias"):
            field = "reasoning_content" if kind == "reasoning" else "reasoning"
            chunk = {"choices": [{"index": 0, "delta": {field: "t" * value}}]}
            inference_route._monitor_openai_chunk(entry, chunk, None)
        elif kind == "thinking":
            delta = {"type": "thinking_delta", "thinking": "t" * value}
            inference_route._monitor_anthropic_payload(
                entry, {"type": "content_block_delta", "delta": delta}
            )
        elif kind == "tool_args":
            monitor.accumulate_openai_tool_call(
                entry,
                choice_index = 0,
                tool_index = 0,
                call_id = "c",
                name_fragment = None,
                arguments_fragment = "a" * value,
            )
        else:
            inference_route._flush_monitor_stream_tool_calls(entry)
    monitor.finish(entry, status)
    [receipt] = receipts
    assert (receipt.prompt_tokens, receipt.completion_tokens, receipt.total_tokens) == expected


def test_every_gguf_reasoning_branch_counts_its_length():
    import inspect
    import re

    source = inspect.getsource(inference_route)
    branches = re.findall(
        r"if (reasoning_delta|final_reasoning|fr):\n(?:\s*#.*\n)*\s*api_monitor\.mark_first_token\(([^)]*)\)",
        source,
    )
    assert len(branches) >= 11
    assert all("output_chars" in args for _, args in branches), branches


def test_streamed_tool_argument_frames_count_toward_a_stopped_estimate(monkeypatch):
    class _Backend(FakeLlamaCppBackend):
        supports_tools = True
        context_length = 8192
        base_url = "http://token-limit-tool-args"
        effective_parallel_slots = 2

        def count_chat_tokens(self, *args, **kwargs):
            return 20

        def _request_reasoning_kwargs(self, *args, **kwargs):
            return {}

        def generate_chat_completion_with_tools(self, **kwargs):
            yield {"type": "tool_args", "tool_name": "render_html", "text": "h" * 300}
            yield {"type": "tool_args", "tool_name": "render_html", "text": "h" * 100}
            yield {"type": "tool_output", "tool_name": "render_html", "text": "o" * 9000}

    monitor = ApiMonitor()
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: _Backend())
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: True)

    async def _select(payload, **_kwargs):
        return [{"type": "function", "function": {"name": "render_html"}}]

    monkeypatch.setattr(inference_route, "_select_request_tools", _select)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    response = TestClient(app).post(
        "/chat/completions",
        json = {
            "messages": [{"role": "user", "content": "draw"}],
            "stream": True,
            "enable_tools": True,
        },
        headers = {"X-Unsloth-Events": "1"},
    )
    assert response.status_code == 200, response.text
    [entry] = monitor.snapshot()
    # The 400 generated argument characters count; the tool's own output does not.
    assert monitor._find_locked(entry["id"]).reply_chars == 400


@pytest.mark.parametrize("healed", [False, True])
def test_responses_tool_arguments_count_once(monkeypatch, healed):
    from types import SimpleNamespace

    from models.inference import ChatCompletionRequest, ResponsesRequest

    monitor = ApiMonitor()
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    entry = monitor.start(
        endpoint = "/v1/responses", method = "POST", model = "m", prompt = "", via_api_key = True
    )
    translator = inference_route._ResponsesStreamTranslator(
        payload = ResponsesRequest(model = "m", input = "hi"),
        chat_req = ChatCompletionRequest(model = "m", messages = [{"role": "user", "content": "hi"}]),
        request = SimpleNamespace(state = SimpleNamespace()),
        monitor_id = entry,
        resp_id = "resp",
        created_at = 0,
        model = "m",
        context_length = None,
        parse_think_markers = False,
        healer = None,
    )
    call = {"id": "c1", "type": "function", "function": {"name": "edit", "arguments": "a" * 400}}
    if healed:
        translator._healed_event_sse([("call", call)])
    else:
        delta = {"tool_calls": [{"index": 0, **call}]}
        list(translator.feed({"choices": [{"index": 0, "delta": delta}]}))
    streamed = monitor._find_locked(entry).reply_chars
    list(translator.finish())
    assert streamed == monitor._find_locked(entry).reply_chars == 404


def test_streaming_and_provider_paths_keep_their_report_watermarks():
    import inspect

    source = inspect.getsource(inference_route)
    # An interrupted safetensors tool stream reports its earlier passes against their watermark.
    assert "reported_chars = _sf_reported_chars if cancel_event.is_set() else None" in source
    assert '_sf_streamed_calls.add(event.get("tool_call_id"))' in source
    assert 'event.get("tool_call_id") not in _sf_streamed_calls' in source
    assert source.count("_sf_settle_streamed_passes()") == 6  # the def and its five exits
    # A stopped Studio-tools provider run keeps its summed usage to the passes that reported.
    assert "_monitor_usage(monitor_id, _summed, reported_chars = _covered_chars[0])" in source
    assert "_monitor_usage(monitor_id, totals)" in source
    assert "on_pass_reported = lambda totals: _monitor_usage(codex_monitor_id, totals)," in source
    # Every non-streaming drain settles through the one tracker (its behaviour is tested below).
    assert source.count("_DrainOutput()") == 5


def test_a_trimmed_prompt_still_estimates_its_full_length(monkeypatch):
    from core.inference import api_monitor as monitor_module

    monkeypatch.setattr(monitor_module, "_MAX_PROMPT_BYTES", 10_000)
    receipts = []
    monitor = ApiMonitor()
    monitor.set_terminal_callback(receipts.append)

    def start(prompt):
        return monitor.start(
            endpoint = "/v1/chat/completions",
            method = "POST",
            model = "m",
            prompt = prompt,
            subject = "owner",
            via_api_key = True,
        )

    entry = start("p" * 40_000)
    start("q" * 4_000)  # retention trims the older running prompt to a preview
    monitor.append_reply(entry, "r" * 40)
    monitor.finish(entry, "cancelled")
    [receipt] = receipts
    assert receipt.prompt_tokens == 10_000


@pytest.mark.parametrize("silent_cancel", [False, True])
def test_a_chatgpt_subscription_stream_settles_a_receipt(monkeypatch, silent_cancel):
    import asyncio
    import json
    from types import SimpleNamespace

    from core.inference import openai_codex_auth, openai_codex_client
    from models.inference import ChatCompletionRequest

    receipts = []
    monitor = ApiMonitor()
    monitor.set_terminal_callback(receipts.append)
    monkeypatch.setattr(inference_route, "api_monitor", monitor)

    def chunk(delta, usage = None):
        body = {"id": "c", "object": "chat.completion.chunk", "model": "gpt-x"}
        body["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
        if usage:
            body["usage"] = usage
        return "data: " + json.dumps(body)

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        async def stream(self, **kwargs):
            if silent_cancel:
                # The client returns on cancel without yielding anything more.
                kwargs["cancel_event"].set()
                return
            yield chunk({"content": "hello"})
            yield chunk({}, {"prompt_tokens": 30, "completion_tokens": 7, "total_tokens": 37})

        async def close(self):
            pass

    async def resolve_access(*args, **kwargs):
        return "token", "acct"

    monkeypatch.setattr(openai_codex_client, "OpenAICodexClient", _Client)
    monkeypatch.setattr(
        openai_codex_client, "subscription_catalog_matches_account", lambda *a: True
    )
    monkeypatch.setattr(openai_codex_client, "restore_subscription_catalog", lambda *a: None)
    monkeypatch.setattr(openai_codex_client, "subscription_catalog_known", lambda *a: True)
    monkeypatch.setattr(openai_codex_client, "offered_subscription_model_ids", lambda *a: {"gpt-x"})
    monkeypatch.setattr(
        openai_codex_client, "offered_subscription_model", lambda *a: {"vision": False}
    )
    monkeypatch.setattr(openai_codex_auth, "load_oauth_bundle", lambda *a: {"account_id": "acct"})
    monkeypatch.setattr(openai_codex_auth, "resolve_access", resolve_access)
    monkeypatch.setattr(
        inference_route.providers_db,
        "get_provider",
        lambda pid: {
            "id": pid,
            "provider_type": "openai_codex",
            "base_url": openai_codex_auth.OPENAI_CODEX_API_BASE,
            "display_name": "ChatGPT",
            "is_enabled": True,
            "models": ["gpt-x"],
        },
    )
    monkeypatch.setattr(inference_route, "validate_provider_base_url", lambda url: url)
    monkeypatch.setattr(inference_route, "_request_has_api_key", lambda request: False)
    monkeypatch.setattr(inference_route, "_request_used_api_key", lambda request: False)
    monkeypatch.setattr(
        inference_route.account_access, "require_connection_model_allowed", lambda *a: None
    )

    class _Request:
        url = SimpleNamespace(path = "/v1/chat/completions")
        method = "POST"
        headers = {}
        state = SimpleNamespace()

        async def is_disconnected(self):
            return False

    payload = ChatCompletionRequest(
        model = "gpt-x",
        provider_id = "chatgpt",
        stream = True,
        messages = [{"role": "user", "content": "hi"}],
    )

    async def run():
        response = await inference_route._proxy_to_external_provider(payload, _Request(), "owner")
        async for _ in response.body_iterator:
            pass

    asyncio.run(run())
    [receipt] = receipts
    if silent_cancel:
        assert receipt.status == "cancelled"
        return
    assert (receipt.prompt_tokens, receipt.completion_tokens, receipt.total_tokens) == (30, 7, 37)
    assert receipt.via_api_key is False


@pytest.mark.parametrize("reported", [False, True])
def test_a_stopped_in_process_message_settles_its_partial_output(monkeypatch, reported):
    receipts = []
    monitor = ApiMonitor()
    monitor.set_terminal_callback(receipts.append)
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    backend = SimpleNamespace(models = {}, active_model_name = None)
    monkeypatch.setattr(inference_route, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_orchestrator_public_model_id", lambda _backend: None)
    monkeypatch.setattr(inference_route, "_monitor_context_length", lambda: None)

    async def stopped_completion(_chat_req, request, _subject):
        # The user stops the run; the in-process backend still returns what it generated.
        request.state.generation_cancel_event.set()
        message = {"role": "assistant", "content": "r" * 400}
        body = {"choices": [{"index": 0, "message": message}]}
        if reported:
            body["usage"] = {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}
        return SimpleNamespace(body = json.dumps(body))

    monkeypatch.setattr(inference_route, "openai_chat_completions", stopped_completion)
    payload = inference_route.AnthropicMessagesRequest(
        model = "m", max_tokens = 16, messages = [{"role": "user", "content": "hi"}]
    )
    request = SimpleNamespace(
        state = SimpleNamespace(), url = SimpleNamespace(path = "/v1/messages"), method = "POST"
    )
    claim = {"spent": 1, "generated": False}
    with override_claim_scope(claim), pytest.raises(asyncio.CancelledError):
        asyncio.run(inference_route._anthropic_in_process_messages(payload, request, "owner"))
    [receipt] = receipts
    # Reported or estimated from 400 characters, the stopped reply is charged once.
    assert receipt.completion_tokens == 100
    assert claim["generated"]


def test_a_whole_responses_reply_counts_thinking_and_calls_beside_its_text(monkeypatch):
    from models.inference import ChatMessage, ResponsesRequest

    receipts = []
    monitor = ApiMonitor()
    monitor.set_terminal_callback(receipts.append)
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    monkeypatch.setattr(inference_route, "_monitor_context_length", lambda: None)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: None)
    monkeypatch.setattr(
        inference_route, "_responses_should_parse_think_markers", lambda *_args: False
    )
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": "a" * 3986}}
    message = {
        "role": "assistant",
        "content": "hell",
        "reasoning_content": "t" * 400,
        "tool_calls": [call],
    }

    async def completion(*_args):
        # No usage: the receipt is estimated from the generated text.
        return {"choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}]}

    monkeypatch.setattr(inference_route, "openai_chat_completions", completion)
    request = SimpleNamespace(
        state = SimpleNamespace(), url = SimpleNamespace(path = "/v1/responses"), method = "POST"
    )
    asyncio.run(
        inference_route._responses_non_streaming(
            ResponsesRequest(model = "m", input = "hi"),
            [ChatMessage(role = "user", content = "hi")],
            request,
            "owner",
        )
    )
    [receipt] = receipts
    # 4 visible + 400 thinking + 4000 for the call ("Tool call: f(...)").
    assert receipt.completion_tokens == 1101


def test_media_routes_are_admitted_against_the_allowance(monkeypatch):
    from fastapi import HTTPException

    from core.inference import token_limit

    def reached():
        raise HTTPException(status_code = 429, detail = "reached")

    monkeypatch.setattr(token_limit, "enforce", reached)
    request = SimpleNamespace(
        state = SimpleNamespace(), url = SimpleNamespace(path = "/v1/audio/transcriptions"), method = "POST"
    )

    async def transcribe():
        async with inference_route._monitored_media_request(
            request, model = "m", prompt = "", subject = "owner"
        ):
            raise AssertionError("ran past an exhausted allowance")

    with pytest.raises(HTTPException) as refused:
        asyncio.run(transcribe())
    assert refused.value.status_code == 429


def _gguf_tool_route(
    monkeypatch,
    events,
    *,
    parse_think = False,
    tools = True,
    status = 200,
    per_call = None,
    extra = None,
):
    class _Backend(FakeLlamaCppBackend):
        supports_tools = True
        context_length = 8192
        base_url = "http://token-limit-tool-drain"
        effective_parallel_slots = 2

        def count_chat_tokens(self, *args, **kwargs):
            return 20

        def _request_reasoning_kwargs(self, *args, **kwargs):
            return {}

        def generate_chat_completion_with_tools(self, **kwargs):
            for event in events:
                if event == "boom":
                    raise RuntimeError("backend died")
                if event == "stop":
                    # The user stops the run while it waits on the approval.
                    for bucket in list(inference_route._CANCEL_REGISTRY.values()):
                        for cancel in list(bucket):
                            cancel.set()
                    event = {"type": "heartbeat"}
                yield event

        def generate_chat_completion(self, **kwargs):
            for event in per_call.pop(0) if per_call else events:
                if event == "boom":
                    raise RuntimeError("backend died")
                if event == "stop":
                    for bucket in list(inference_route._CANCEL_REGISTRY.values()):
                        for cancel in list(bucket):
                            cancel.set()
                    continue
                yield event

    receipts = []
    monitor = ApiMonitor()
    monitor.set_terminal_callback(receipts.append)
    monkeypatch.setattr(inference_route, "api_monitor", monitor)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: _Backend())
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: tools)
    monkeypatch.setattr(
        inference_route, "_responses_should_parse_think_markers", lambda *_args: parse_think
    )

    async def _select(payload, **_kwargs):
        return [{"type": "function", "function": {"name": "web_search"}}]

    monkeypatch.setattr(inference_route, "_select_request_tools", _select)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    response = TestClient(app, raise_server_exceptions = False).post(
        "/chat/completions",
        json = {
            "messages": [{"role": "user", "content": "search it"}],
            "stream": False,
            "enable_tools": tools,
            "cancel_id": "token-limit-drain",
            **(extra or {}),
        },
    )
    assert response.status_code == status, response.text
    [receipt] = receipts
    return receipt


def test_a_whole_tool_run_without_a_final_frame_keeps_each_pass_report(monkeypatch):
    receipt = _gguf_tool_route(
        monkeypatch,
        [
            {"type": "context_usage", "prompt_tokens": 900, "completion_tokens": 100},
            {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_1",
                "arguments": {"query": "x"},
                "awaiting_confirmation": True,
            },
            {"type": "context_usage", "prompt_tokens": 1100, "completion_tokens": 200},
            # Stopped at the approval wait: no final metadata frame.
        ],
    )
    assert (receipt.prompt_tokens, receipt.completion_tokens) == (1100, 300)


@pytest.mark.parametrize("tools", [True, False])
def test_a_whole_reply_counts_thinking_split_from_it(monkeypatch, tools):
    thought = "<think>" + "t" * 400 + "</think>"
    receipt = _gguf_tool_route(
        monkeypatch,
        [{"type": "content", "text": thought} if tools else thought],
        parse_think = True,
        tools = tools,
    )
    # 400 thinking characters plus the 15 of its markers, which the model generated too.
    assert receipt.completion_tokens == 104


def test_a_stopped_whole_tool_run_charges_its_reported_preamble_once(monkeypatch):
    receipt = _gguf_tool_route(
        monkeypatch,
        [
            {"type": "content", "text": "hi there"},
            {"type": "context_usage", "prompt_tokens": 900, "completion_tokens": 100},
            {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_1",
                "arguments": {"query": "x"},
                "awaiting_confirmation": True,
            },
            "stop",
            {"type": "content", "text": "never sent"},
        ],
    )
    assert receipt.status == "cancelled"
    assert (receipt.prompt_tokens, receipt.completion_tokens) == (900, 100)


def test_a_provider_stream_stopped_before_any_output_settles_as_cancelled(monkeypatch):
    import httpx

    from core.inference import external_provider as ep
    from core.inference import npu_backend as nb
    from models.inference import ChatCompletionRequest

    managed = nb.ManagedUpstream(
        provider_type = "lemonade",
        base_url = "http://127.0.0.1:9/v1",
        api_key = "k",
        model = "m-FLM",
        public_model = "lemonade:m-FLM",
        supports_vision = False,
        supports_tools = False,
        supports_reasoning = False,
        context_length = 8192,
    )

    def handle(_request):
        # The user stops the run (by cancel ID) before the first token; no [DONE] arrives.
        for bucket in list(inference_route._CANCEL_REGISTRY.values()):
            for cancel in list(bucket):
                cancel.set()
        return httpx.Response(200, headers = {"content-type": "text/event-stream"}, content = b"")

    async def run():
        async with httpx.AsyncClient(transport = httpx.MockTransport(handle)) as client:
            monkeypatch.setattr(ep, "_http_client", client)
            monkeypatch.setattr(ep, "_loopback_http_client", client)
            monitor = ApiMonitor(max_entries = 3)
            monkeypatch.setattr(inference_route, "api_monitor", monitor)
            payload = ChatCompletionRequest(
                messages = [{"role": "user", "content": "hi"}],
                stream = True,
                cancel_id = "token-limit-provider-stop",
            )

            async def disconnected():
                return False

            request = SimpleNamespace(
                headers = {},
                state = SimpleNamespace(skip_api_monitor = False),
                url = SimpleNamespace(path = "/v1/chat/completions"),
                method = "POST",
                is_disconnected = disconnected,
            )
            response = await inference_route._proxy_to_external_provider(
                payload, request, managed = managed
            )
            body = [part async for part in response.body_iterator]
            return body, monitor

    body, monitor = asyncio.run(run())
    assert any(b"[DONE]" in (part if isinstance(part, bytes) else part.encode()) for part in body)
    # Cancelled, not completed: an empty stop gives the override back.
    assert monitor.snapshot()[0]["status"] == "cancelled"


def test_the_tool_loop_marks_where_reported_passes_end(monkeypatch):
    import threading

    import core.inference.studio_tool_loop as loop_mod
    from core.inference.studio_tool_loop import (
        ToolLoopPolicy,
        ToolLoopRun,
        stream_with_studio_tools,
    )

    monkeypatch.setattr(loop_mod, "execute_tool", lambda name, arguments, **kwargs: "RESULT")
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda name, args: False)
    cancel = threading.Event()

    def sse(payload):
        return "data: " + json.dumps(payload)

    call = {
        "index": 0,
        "id": "c1",
        "function": {"name": "web_search", "arguments": '{"query":"x"}'},
    }
    usage = {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}
    turns = [
        [
            sse({"choices": [{"index": 0, "delta": {"content": "a" * 40}}]}),
            sse({"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}),
            sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
            sse({"choices": [], "usage": usage}),
            "data: [DONE]",
        ],
        # The later pass is stopped mid-answer, before it reports any usage.
        [sse({"choices": [{"index": 0, "delta": {"content": "b" * 400}}]}), "stop"],
    ]

    class _Transport:
        heals_text_tool_calls = True

        def stream(self, **_kwargs):
            lines = turns.pop(0) if turns else ["data: [DONE]"]

            async def generate():
                for line in lines:
                    if line == "stop":
                        cancel.set()
                        return
                    yield line

            return generate()

    streamed = [0]
    marks = []
    tool = {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }

    async def run():
        generator = stream_with_studio_tools(
            _Transport(),
            run = ToolLoopRun(
                messages = [{"role": "user", "content": "hi"}], session_id = "s", thread_id = "t"
            ),
            policy = ToolLoopPolicy(
                tools = [tool],
                max_calls = 25,
                timeout = 300,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
                on_pass_reported = lambda totals: marks.append((streamed[0], totals["total_tokens"])),
            ),
            cancel_event = cancel,
        )
        async for line in generator:
            # Stands in for the relay, which counts each line before reading the next.
            try:
                payload = json.loads(line[len("data: ") :])
            except ValueError:
                continue
            for choice in payload.get("choices") or [] if isinstance(payload, dict) else []:
                content = (choice.get("delta") or {}).get("content")
                if isinstance(content, str):
                    streamed[0] += len(content)

    asyncio.run(asyncio.wait_for(run(), timeout = 30.0))
    # One reported pass with its usage, marked after its 40 characters and before the stopped 400.
    assert marks == [(40, 1000)]
    assert streamed[0] >= 440


@pytest.mark.parametrize(
    "events, expected",
    [
        # Output, then the backend dies before any pass reports: the text is estimated.
        ([{"type": "content", "text": "r" * 400}, "boom"], 100),
        # A reported pass, then a failure: its report stands and covers its text.
        (
            [
                {"type": "content", "text": "hi there"},
                {"type": "context_usage", "prompt_tokens": 900, "completion_tokens": 100},
                "boom",
            ],
            100,
        ),
    ],
)
def test_a_failed_whole_tool_run_keeps_what_it_generated(monkeypatch, events, expected):
    receipt = _gguf_tool_route(monkeypatch, events, status = 500)
    assert receipt.status == "error"
    assert receipt.completion_tokens == expected


def test_a_failed_whole_reply_keeps_what_it_generated(monkeypatch):
    receipt = _gguf_tool_route(monkeypatch, ["r" * 400, "boom"], tools = False, status = 500)
    assert receipt.status == "error"
    assert receipt.completion_tokens == 100


def test_the_codex_tool_loop_forwards_the_pass_report_hook(monkeypatch):
    from core.inference import openai_codex_tool_loop as codex_loop

    seen = {}

    def capture(
        transport,
        *,
        run,
        policy,
        cancel_event,
        mcp_image = None,
    ):
        seen["hook"] = policy.on_pass_reported
        return iter(())

    monkeypatch.setattr(codex_loop, "stream_with_studio_tools", capture)
    hook = lambda totals: None  # noqa: E731
    policy = SimpleNamespace(
        tools = [],
        max_calls = 1,
        timeout = 1,
        permission_mode = "off",
        confirm_calls = False,
        bypass_permissions = False,
        rag_scope = None,
        nudge_tool_calls = None,
        deduplicate_tool_calls = None,
        sandbox_level = "high",
    )
    run = SimpleNamespace(
        messages = [],
        session_id = None,
        thread_id = None,
        model = "m",
        tool_choice = None,
        continue_final_message = False,
        supports_vision = False,
        promoted_image_parts = (),
    )
    codex_loop.stream_codex_with_studio_tools(
        None, run = run, policy = policy, cancel_event = None, on_pass_reported = hook
    )
    assert seen["hook"] is hook


def test_a_stopped_mlx_completion_without_stats_is_estimated(monkeypatch):
    from . import test_openai_tool_passthrough as passthrough

    class _NoStats(passthrough._MLXCompletionBackend):
        def generate_completion(self, prompt_ids, cancel_event, stats_holder, **kw):
            if kw["stop"] == ["partial"] and not getattr(self, "reported_one", False):
                # The first choice finishes and reports; the second is the stopped one.
                self.reported_one = True
                yield "a" * 400
                usage = {"prompt_tokens": 2, "completion_tokens": 700, "total_tokens": 702}
                stats_holder["stats"] = {"usage": usage, "finish_reason": "stop"}
                return
            if kw["stop"] == ["fails"]:
                from core.inference.orchestrator import GenStreamError

                # A backend error after decoding began.
                yield "r" * 400
                yield GenStreamError("backend died")
                return
            if kw["stop"] not in (["nostats"], ["partial"]):
                yield from super().generate_completion(prompt_ids, cancel_event, stats_holder, **kw)
                return
            # Stopped before gen_done: text streamed, no stats ever reported.
            cancel_event.set()
            yield "r" * 400
            stats_holder["stats"] = {}

    receipts = []

    def monitor(**kwargs):
        made = ApiMonitor(**kwargs)
        made.set_terminal_callback(receipts.append)
        return made

    class _RowFails(_NoStats):
        def generate_completion_batch(self, rows, cancel_event, stats_holder, **kw):
            if kw["stop"] != ["rowfail"]:
                yield from super().generate_completion_batch(rows, cancel_event, stats_holder, **kw)
                return
            from core.inference.orchestrator import GenStreamError

            # Row 0 finishes and reports; row 1 is mid-answer when the batch fails.
            yield 0, "a" * 400
            usage = {"prompt_tokens": 2, "completion_tokens": 700, "total_tokens": 702}
            stats_holder["stats"] = [{"usage": usage}, {}]
            yield 1, "r" * 400
            yield GenStreamError("backend died")

    monkeypatch.setattr(passthrough, "_MLXCompletionBackend", _RowFails)
    monkeypatch.setattr(passthrough, "ApiMonitor", monitor)
    passthrough._run_mlx_completion(monkeypatch, {"prompt": "P", "stop": "nostats"})
    # A reported choice keeps its count; only the stopped one's 400 characters are estimated.
    passthrough._run_mlx_completion(monkeypatch, {"prompt": "P", "n": 2, "stop": "partial"})
    with pytest.raises(Exception):
        passthrough._run_mlx_completion(monkeypatch, {"prompt": "P", "stop": "fails"})
    with pytest.raises(Exception):
        passthrough._run_mlx_completion(monkeypatch, {"prompt": "P", "n": 2, "stop": "rowfail"})
    alone, batch, failed, row_failed = receipts
    assert alone.status == batch.status == "cancelled"
    # A failed batch keeps the row that reported and estimates only the unfinished one.
    assert (row_failed.status, row_failed.completion_tokens) == ("error", 800)
    # A failed drain still settles what it generated.
    assert (failed.status, failed.completion_tokens) == ("error", 100)
    # The client's zero stood in for missing stats; the 400 characters are estimated.
    assert alone.completion_tokens == 100
    assert batch.completion_tokens == 800


def test_a_suppressed_drain_settles_into_its_wrappers_row():
    token = inference_route._monitor_perf_sink.set({"monitor_id": "outer"})
    try:
        assert inference_route._settle_target(None) == "outer"
        assert inference_route._settle_target("own") == "own"
    finally:
        inference_route._monitor_perf_sink.reset(token)
    assert inference_route._settle_target(None) is None


def test_choice_labels_alone_are_not_generated_output():
    monitor = ApiMonitor()
    entry = monitor.start(
        endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "", via_api_key = True
    )
    claim = {"spent": 1, "generated": False}
    with override_claim_scope(claim):
        empty = {"role": "assistant", "content": ""}
        choices = [{"index": 0, "message": empty}, {"index": 1, "message": dict(empty)}]
        monitor_route = inference_route.api_monitor
        try:
            inference_route.api_monitor = monitor
            inference_route._monitor_openai_chunk(entry, {"choices": choices})
        finally:
            inference_route.api_monitor = monitor_route
    # "Choice 1:" / "Choice 2:" are the preview's, not the model's: nothing was generated.
    assert not claim["generated"]
    assert monitor.reply_chars(entry) == 0


def test_a_stopped_later_choice_is_estimated_beside_the_reported_ones(monkeypatch):
    usage = {"prompt_tokens": 9, "completion_tokens": 700, "total_tokens": 709}
    receipt = _gguf_tool_route(
        monkeypatch,
        [],
        tools = False,
        extra = {"n": 2},
        per_call = [
            ["a" * 400, {"type": "metadata", "usage": usage, "finish_reason": "stop"}],
            # The user stops the run partway through the second choice.
            ["r" * 400, "stop"],
        ],
    )
    assert receipt.status == "cancelled"
    # 700 reported for the first choice, plus 400 unreported characters for the second.
    assert receipt.completion_tokens == 800


@pytest.mark.parametrize(
    "ending, status, code", [("stop", "cancelled", 200), ("boom", "error", 500)]
)
def test_whole_tool_run_arguments_are_generated_output(monkeypatch, ending, status, code):
    receipt = _gguf_tool_route(
        monkeypatch,
        [{"type": "tool_args", "tool_name": "render_html", "text": "h" * 400}, ending],
        status = code,
    )
    assert (receipt.status, receipt.completion_tokens) == (status, 100)


@pytest.mark.parametrize(
    "ending, status, code", [("stop", "cancelled", 200), ("boom", "error", 500)]
)
def test_reported_arguments_are_not_charged_again(monkeypatch, ending, status, code):
    receipt = _gguf_tool_route(
        monkeypatch,
        [
            {"type": "tool_args", "tool_name": "render_html", "text": "h" * 400},
            {"type": "context_usage", "prompt_tokens": 900, "completion_tokens": 100},
            # The next pass writes 80 more characters, unreported, before it ends.
            {"type": "tool_args", "tool_name": "render_html", "text": "h" * 80},
            ending,
        ],
        status = code,
    )
    assert (receipt.status, receipt.completion_tokens) == (status, 120)


def _drain_receipt(
    feed,
    status = "cancelled",
    prompt = "",
):
    """Drives one _DrainOutput the way a drain does, then settles and finishes its row."""
    receipts = []
    monitor = ApiMonitor()
    monitor.set_terminal_callback(receipts.append)
    entry = monitor.start(
        endpoint = "/v1/chat/completions",
        method = "POST",
        model = "m",
        prompt = prompt,
        subject = "owner",
        via_api_key = True,
    )
    out = inference_route._DrainOutput()
    route_monitor = inference_route.api_monitor
    inference_route.api_monitor = monitor
    try:
        feed(out, entry)
        if status == "error":
            out.settle(entry)
            monitor.fail(entry, "backend died")
        else:
            monitor.finish(entry, status)
    finally:
        inference_route.api_monitor = route_monitor
    [receipt] = receipts
    return receipt


def _usage(completion):
    return {"prompt_tokens": 9, "completion_tokens": completion, "total_tokens": 9 + completion}


def _settled(out, entry):
    out.settle(entry)


@pytest.mark.parametrize(
    "steps, expected",
    [
        # Output with no report is estimated in full (4 characters a token).
        ([("text", "r" * 400)], 100),
        # Cumulative text is counted once, however many snapshots arrive.
        ([("text", "r" * 200), ("text", "r" * 400)], 100),
        # A report covers what came before it; only later output is estimated.
        ([("text", "r" * 400), ("report", 100), ("args", 80)], 120),
        # A later turn after a report is its own text, not a continuation of the reported one.
        ([("text", "r" * 400), ("report", 100), ("text", "r" * 40)], 110),
        ([("text", "r" * 40), ("report", 100), ("text", "r" * 400)], 200),
        # A finalized call's arguments follow their pass's report and are covered by it.
        ([("text", "r" * 400), ("report", 100), ("covered_args", 400)], 100),
        # Choices: a report counts only its own choice; a stopped one is estimated.
        ([("text", "a" * 400), ("choice_report", 700), ("finish",), ("text", "r" * 400)], 800),
        # A parallel batch's live texts are output, and so are rows a fallback discarded.
        ([("live", ["r" * 200, "r" * 200])], 100),
        ([("discard", 400), ("text", "a" * 40), ("choice_report", 10), ("finish",)], 110),
    ],
)
@pytest.mark.parametrize("status", ["cancelled", "error"])
def test_a_drain_is_charged_its_reports_plus_the_output_after_them(steps, expected, status):
    def feed(out, entry):
        for step in steps:
            kind, *value = step
            if kind == "text":
                out.text(value[0])
            elif kind == "args":
                out.add(value[0])
            elif kind == "discard":
                out.discard(value[0])
            elif kind == "covered_args":
                out.add(value[0], covered = True)
            elif kind == "report":
                out.report(_usage(value[0]))
            elif kind == "choice_report":
                out.report(_usage(value[0]), chars = len(out.current))
            elif kind == "finish":
                out.finish()
            elif kind == "live":
                out.live = value[0]
        if status == "cancelled":
            # A stop settles through the success path's charge, not settle().
            inference_route.api_monitor.set_reply(entry, out.preview(), output_chars = out.total())
            out.charge(entry, out.usage, completed = False)

    assert _drain_receipt(feed, status).completion_tokens == expected


def test_a_completed_drain_is_debited_output_its_reports_never_counted():
    def feed(out, entry):
        # The batch discarded 400 characters; the fallback's 200 tokens are reported.
        out.discard(400)
        out.text("a" * 800)
        out.report(_usage(200), chars = 800)
        out.finish()
        inference_route.api_monitor.set_reply(entry, out.preview(), output_chars = out.total())
        out.charge(entry, out.usage, completed = True)

    assert _drain_receipt(feed, "completed").completion_tokens == 300


def test_a_completed_drain_without_any_report_is_estimated_not_debited():
    def feed(out, entry):
        out.text("r" * 400)
        inference_route.api_monitor.set_reply(entry, out.preview(), output_chars = out.total())
        # An all-zero placeholder is no report, so nothing is debited on top of it.
        out.charge(entry, _usage(0) | {"prompt_tokens": 0, "total_tokens": 0}, completed = True)

    receipt = _drain_receipt(feed, "completed", prompt = "p" * 40)
    # Both sides estimated, the prompt included: a debit would have recorded a zero prompt.
    assert (receipt.prompt_tokens, receipt.completion_tokens) == (10, 100)


def test_observed_stats_are_a_report_of_everything_so_far():
    def feed(out, entry):
        first = {"usage": _usage(100)}
        out.observe(first)
        out.text("r" * 400)
        out.observe(first)  # Unchanged stats report nothing new.
        out.observe({"usage": _usage(100)})  # A replaced value covers the 400 characters.
        out.text("r" * 40)
        out.settle(entry)

    assert _drain_receipt(feed, "error").completion_tokens == 110


def test_a_completed_choice_without_stats_keeps_the_reported_count():
    def feed(out, entry):
        # As on main: a finished choice that published no stats is not debited an estimate.
        out.text("a" * 40)
        out.report(_usage(3), chars = 40)
        out.finish()
        out.text("second")
        out.finish()
        inference_route.api_monitor.set_reply(entry, out.preview(), output_chars = out.total())
        out.charge(entry, out.usage, completed = True)

    assert _drain_receipt(feed, "completed").completion_tokens == 3
