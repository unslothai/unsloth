# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Numeric text must not overcommit the shared KV pool through a character estimate."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.inference.llama_admission import LlamaAdmissionQueue
import routes.inference as inference


def _llama_httpx():
    # Patch the module llama_cpp resolves; another test may swap sys.modules['httpx'].
    from core.inference import llama_cpp
    return llama_cpp.httpx


def _backend(count):
    return SimpleNamespace(
        base_url = "test-token-count",
        context_length = 30000,
        effective_parallel_slots = 3,
        count_chat_tokens = Mock(return_value = count),
        _request_reasoning_kwargs = Mock(return_value = {"enable_thinking": False}),
    )


def _payload():
    return SimpleNamespace(
        messages = [{"role": "user", "content": " ".join(map(str, range(1000, 5500)))}],
        max_tokens = 1024,
        enable_thinking = False,
        reasoning_effort = None,
        preserve_thinking = None,
    )


def test_prepared_legacy_image_is_charged_only_once():
    import base64
    import io
    from PIL import Image
    from models.inference import ChatCompletionRequest

    image = io.BytesIO()
    Image.new("RGB", (1, 1)).save(image, format = "PNG")
    backend = _backend(42)
    backend.is_vision = True
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "Describe this image"}],
        image_base64 = base64.b64encode(image.getvalue()).decode(),
    )
    messages = inference._openai_messages_for_passthrough(payload, vision = True)
    body = {"messages": messages}
    tokens = inference._count_gguf_admission_prompt(backend, payload, messages, prepared_body = body)
    assert tokens == 42 + inference._openai_llama_admission_image_tokens(backend)


def test_passthrough_prices_the_prepared_prompt_before_upstream_dispatch(monkeypatch):
    async def scenario():
        backend = _backend(600)
        backend.context_length = 1024
        backend.effective_parallel_slots = 5
        payload = _payload()
        payload.max_tokens = 64
        body = {"messages": payload.messages, "max_tokens": 64, "chat_template_kwargs": {}}

        async def build(*args, **kwargs):
            return body

        async def upstream(*args, **kwargs):
            assert backend.count_chat_tokens.call_count == 1
            assert queue.snapshot().committed == 664
            assert kwargs["prepared_body"] is body
            return {"ok": True}

        queue = LlamaAdmissionQueue("passthrough-dispatch")
        monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _: queue)
        monkeypatch.setattr(inference, "_build_openai_passthrough_body_async", build)
        monkeypatch.setattr(inference, "_openai_passthrough_non_streaming_upstream", upstream)
        assert await inference._openai_passthrough_non_streaming(
            backend, payload, "test-model"
        ) == {"ok": True}
        assert queue.snapshot().active == 0

    asyncio.run(scenario())


def test_numeric_prompts_wait_for_room_but_short_prompts_still_overlap(monkeypatch):
    async def scenario(count):
        queue = LlamaAdmissionQueue("counted")
        monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _: queue)
        backend = _backend(count)
        payload = _payload()
        reservations = []
        for _ in range(3):
            reservation, _ = await inference._reserve_counted_gguf_chat(
                request = None,
                llama_backend = backend,
                payload = payload,
                messages = payload.messages,
            )
            reservations.append(reservation)
        leases = [r.lease_nowait() for r in reservations]
        if count == 22560:
            assert leases[0] is not None
            assert leases[1:] == [None, None]
            assert queue.snapshot().committed == 23584
            leases[0].release()
            await asyncio.sleep(0)
            assert reservations[1].lease_nowait() is not None
        else:
            assert all(lease is not None for lease in leases)
        assert backend.count_chat_tokens.call_count == 3

    asyncio.run(scenario(22560))
    asyncio.run(scenario(100))


def test_counts_prepared_messages_and_tools_with_generation_options():
    backend = _backend(22560)
    payload = _payload()
    prepared = [{"role": "system", "content": "Injected system instructions"}] + payload.messages
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    count = inference._count_gguf_admission_prompt(backend, payload, prepared, tools)
    assert count == 22560
    args, kwargs = backend.count_chat_tokens.call_args
    assert args[0] == prepared
    assert kwargs == dict(
        tools = tools,
        strict = True,
        prefer_native = True,
        chat_template_kwargs = {"enable_thinking": False},
        continue_final_message = False,
    )
    assert (
        inference._openai_llama_admission_tokens(
            payload,
            budget = 30000,
            capacity = 3,
            injected_tools = tools,
            counted_prompt_tokens = count,
        )
        == 23584
    )


@pytest.mark.parametrize("result", [0, -1, None, True, "22560"])
def test_invalid_counts_reserve_the_entire_pool(result):
    payload = _payload()
    assert (
        inference._count_gguf_admission_prompt(_backend(result), payload, payload.messages) == 30000
    )


def test_tokenizer_failure_reserves_the_entire_pool():
    backend = _backend(0)
    backend.count_chat_tokens.side_effect = RuntimeError("tokenizer unavailable")
    payload = _payload()
    assert inference._count_gguf_admission_prompt(backend, payload, payload.messages) == 30000


def test_passthrough_tool_prompt_queues_using_its_rendered_count(monkeypatch):
    async def scenario():
        queue = LlamaAdmissionQueue("passthrough-counted")
        monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _: queue)
        backend = _backend(600)
        backend.context_length = 1024
        backend.effective_parallel_slots = 5
        payload = _payload()
        payload.max_tokens = 64
        body = {
            "messages": [{"role": "user", "content": "Count numbers."}],
            "tools": [{"type": "function", "function": {"name": "unused", "parameters": {}}}],
            "tool_choice": "none",
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 64,
        }
        reservations = []
        for _ in range(3):
            reservation, _, prepared = await inference._reserve_counted_gguf_passthrough(
                request = None, llama_backend = backend, payload = payload, body = body
            )
            assert prepared is body
            reservations.append(reservation)
        assert queue.snapshot().active == 1
        assert queue.snapshot().queued == 2
        assert queue.snapshot().committed == 664
        args, kwargs = backend.count_chat_tokens.call_args
        assert args[0] == body["messages"]
        assert kwargs["tools"] == body["tools"]
        assert kwargs["template_options"] is body
        assert kwargs["chat_template_kwargs"] == body["chat_template_kwargs"]
        reservations[0].lease_nowait().release()
        await asyncio.sleep(0)
        assert reservations[1].lease_nowait() is not None
        reservations[1].lease_nowait().release()
        reservations[2].cancel()
        assert queue.snapshot().active == 0
        assert queue.snapshot().queued == 0

    asyncio.run(scenario())


def test_prompt_counter_forwards_passthrough_template_options(monkeypatch):
    from types import MethodType
    from core.inference.llama_cpp import LlamaCppBackend

    httpx = _llama_httpx()
    captured = []

    def respond(request):
        import json

        captured.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions/input_tokens"
        return httpx.Response(200, json = {"input_tokens": 42})

    client_type = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client_type(transport = httpx.MockTransport(respond), **kw)
    )
    backend = _backend(42)
    backend.base_url = "http://llama.test"
    backend.is_loaded = True
    backend.markup_profile = None
    backend._auth_headers = None
    backend.count_chat_tokens = MethodType(LlamaCppBackend.count_chat_tokens, backend)
    options = {"tool_choice": "none", "parallel_tool_calls": False, "messages": "ignored"}
    messages = [{"role": "user", "content": "Hello"}]
    assert (
        backend.count_chat_tokens(
            messages, strict = True, prefer_native = True, template_options = options
        )
        == 42
    )
    assert captured == [{"messages": messages, "tool_choice": "none", "parallel_tool_calls": False}]


def test_tool_recost_keeps_the_model_count(monkeypatch):
    async def scenario():
        queue = LlamaAdmissionQueue("recost")
        monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _: queue)
        backend = _backend(22560)
        payload = _payload()
        reservation, _ = await inference._reserve_counted_gguf_chat(
            request = None,
            llama_backend = backend,
            payload = payload,
            messages = payload.messages,
            tool_loop = True,
        )
        assert reservation.lease_nowait() is not None
        inference._openai_llama_admission_recost(
            reservation,
            payload.messages,
            request = None,
            llama_backend = backend,
            payload = payload,
            count_prepared_prompt = True,
        )
        assert queue.snapshot().committed == 23584

    asyncio.run(scenario())


@pytest.mark.parametrize("failed_path", ["legacy", "native", "unsupported", "invalid", "timeout"])
def test_exact_count_endpoint_failover_preserves_short_chat_concurrency(monkeypatch, failed_path):
    httpx = _llama_httpx()
    from types import MethodType
    from core.inference.llama_cpp import LlamaCppBackend

    calls = []

    def respond(request):
        path = request.url.path
        calls.append(path)
        if path == "/v1/chat/completions/input_tokens":
            if failed_path == "timeout":
                raise httpx.ReadTimeout("count timed out", request = request)
            if failed_path in ("native", "unsupported"):
                return httpx.Response(404 if failed_path == "unsupported" else 503)
            if failed_path == "invalid":
                return httpx.Response(200, json = {"input_tokens": True})
            return httpx.Response(200, json = {"input_tokens": 20})
        if failed_path == "legacy":
            return httpx.Response(503)
        if path == "/apply-template":
            return httpx.Response(200, json = {"prompt": "rendered prompt"})
        assert path == "/tokenize"
        return httpx.Response(200, json = {"tokens": list(range(20))})

    client_type = httpx.Client
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx, "Client", lambda **kw: client_type(transport = transport, **kw))
    backend = _backend(20)
    backend.base_url = "http://llama.test"
    backend.is_loaded = True
    backend.markup_profile = None
    backend._auth_headers = None
    backend.count_chat_tokens = MethodType(LlamaCppBackend.count_chat_tokens, backend)
    payload = _payload()
    payload.messages = [{"role": "user", "content": "Hello"}]

    async def scenario():
        queue = LlamaAdmissionQueue("endpoint-failover")
        monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _: queue)
        reservations = await asyncio.gather(
            *(
                inference._reserve_counted_gguf_chat(
                    request = None,
                    llama_backend = backend,
                    payload = payload,
                    messages = payload.messages,
                )
                for _ in range(3)
            )
        )
        leases = [reservation.lease_nowait() for reservation, _ in reservations]
        try:
            assert all(lease is not None for lease in leases)
            assert queue.snapshot().committed == 3 * (20 + 1024)
        finally:
            for (reservation, _), lease in zip(reservations, leases):
                if lease is not None:
                    lease.release()
                else:
                    reservation.cancel()

    asyncio.run(scenario())
    native_calls = calls.count("/v1/chat/completions/input_tokens")
    if failed_path == "legacy":
        # A native answer is kept per llama-server process, so identical chats racing here may share it.
        assert 1 <= native_calls <= 3
    else:
        # A failed native count is never kept: every reservation asks the endpoint again.
        assert native_calls == 3
    assert calls.count("/apply-template") == (0 if failed_path == "legacy" else 3)


def test_native_count_preserves_rendering_options_and_tools(monkeypatch):
    httpx = _llama_httpx()
    import json
    from types import MethodType
    from core.inference.llama_cpp import LlamaCppBackend

    bodies = []

    def respond(request):
        assert request.url.path == "/v1/chat/completions/input_tokens"
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json = {"input_tokens": 22560})

    client_type = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client_type(transport = httpx.MockTransport(respond), **kw)
    )
    backend = _backend(22560)
    backend.base_url = "http://llama.test"
    backend.is_loaded = True
    backend.markup_profile = None
    backend._auth_headers = None
    backend.count_chat_tokens = MethodType(LlamaCppBackend.count_chat_tokens, backend)
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Partial"}]
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
    assert (
        backend.count_chat_tokens(
            messages,
            system = "System instructions",
            tools = tools,
            strict = True,
            chat_template_kwargs = {"enable_thinking": False},
            continue_final_message = True,
            prefer_native = True,
        )
        == 22560
    )
    assert bodies == [
        {
            "messages": [{"role": "system", "content": "System instructions"}] + messages,
            "tools": tools,
            "chat_template_kwargs": {"enable_thinking": False},
            "continue_final_message": True,
            "add_generation_prompt": False,
        }
    ]


def test_all_count_endpoints_unavailable_still_reserves_pool(monkeypatch):
    httpx = _llama_httpx()
    from types import MethodType
    from core.inference.llama_cpp import LlamaCppBackend

    client_type = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kw: client_type(
            transport = httpx.MockTransport(lambda _: httpx.Response(503)), **kw
        ),
    )
    backend = _backend(0)
    backend.base_url = "http://llama.test"
    backend.is_loaded = True
    backend.markup_profile = None
    backend._auth_headers = None
    backend.count_chat_tokens = MethodType(LlamaCppBackend.count_chat_tokens, backend)
    payload = _payload()
    assert inference._count_gguf_admission_prompt(backend, payload, payload.messages) == 30000


def test_media_is_charged_by_allowance_and_not_sent_to_the_count():
    backend = _backend(20)
    payload = _payload()
    payload.messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ],
        }
    ]
    count = inference._count_gguf_admission_prompt(backend, payload, payload.messages)
    assert count == 20 + inference._openai_llama_admission_image_tokens(backend)
    assert backend.count_chat_tokens.call_args.kwargs["prefer_native"] is False
    # llama-server rejects the '[image]' placeholder, and a failed count reserves the whole pool.
    sent = backend.count_chat_tokens.call_args.args[0]
    assert [part["type"] for part in sent[0]["content"]] == ["text"]


def test_counting_recovers_after_a_complete_outage(monkeypatch):
    async def scenario():
        queue = LlamaAdmissionQueue("count-recovery")
        monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _: queue)
        backend = _backend(20)
        payload = _payload()
        payload.messages = [{"role": "user", "content": "Hello"}]
        backend.count_chat_tokens.side_effect = RuntimeError("both count paths unavailable")
        first, _ = await inference._reserve_counted_gguf_chat(
            request = None, llama_backend = backend, payload = payload, messages = payload.messages
        )
        lease = first.lease_nowait()
        assert lease is not None
        assert queue.snapshot().committed == 30000
        lease.release()
        backend.count_chat_tokens.side_effect = None
        reservations = [
            (
                await inference._reserve_counted_gguf_chat(
                    request = None, llama_backend = backend, payload = payload, messages = payload.messages
                )
            )[0]
            for _ in range(3)
        ]
        leases = [reservation.lease_nowait() for reservation in reservations]
        try:
            assert all(lease is not None for lease in leases)
            assert queue.snapshot().committed == 3 * (20 + 1024)
        finally:
            for reservation, lease in zip(reservations, leases):
                if lease is not None:
                    lease.release()
                else:
                    reservation.cancel()

    asyncio.run(scenario())


def test_exact_count_preserves_video_allowance(monkeypatch):
    backend = _backend(20)
    payload = _payload()
    monkeypatch.setattr(inference, "_conversation_video_clips", lambda _: 2)
    media = Mock(return_value = 4096)
    monkeypatch.setattr(inference, "_openai_llama_admission_media_tokens", media)
    assert inference._count_gguf_admission_prompt(backend, payload, payload.messages) == 4116
    assert media.call_args.kwargs["message_video_clips"] == 2


def test_prepared_message_parsing_runs_off_the_event_loop(monkeypatch):
    import threading

    loop_thread = threading.get_ident()
    parse = inference._openai_llama_admission_messages_for_estimate
    seen = []

    def checked(*args, **kwargs):
        seen.append(threading.get_ident())
        assert threading.get_ident() != loop_thread
        return parse(*args, **kwargs)

    monkeypatch.setattr(inference, "_openai_llama_admission_messages_for_estimate", checked)

    async def scenario():
        payload = _payload()
        reservation, _ = await inference._reserve_counted_gguf_chat(
            request = None, llama_backend = _backend(20), payload = payload, messages = payload.messages
        )
        reservation.cancel()

    asyncio.run(scenario())
    assert seen and all(thread != loop_thread for thread in seen)


@pytest.mark.parametrize("continue_request", [False, True])
def test_tool_recost_rechecks_continuation_after_tool_result(monkeypatch, continue_request):
    async def scenario():
        queue = LlamaAdmissionQueue("continuation-recost")
        monkeypatch.setattr(inference, "get_llama_admission_queue", lambda _: queue)
        backend = _backend(12000)
        payload = _payload()
        payload.continue_final_message = continue_request
        payload.messages = [
            {"role": "user", "content": "Look up the result"},
            {"role": "assistant", "content": "Let me check."},
        ]
        reservation, _ = await inference._reserve_counted_gguf_chat(
            request = None,
            llama_backend = backend,
            payload = payload,
            messages = payload.messages,
            tool_loop = True,
        )
        lease = reservation.lease_nowait()
        assert lease is not None
        try:
            assert (
                backend.count_chat_tokens.call_args.kwargs["continue_final_message"]
                is continue_request
            )
            call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
            conversation = [
                payload.messages[0],
                {**payload.messages[1], "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Found it"},
            ]
            inference._openai_llama_admission_recost(
                reservation,
                conversation,
                request = None,
                llama_backend = backend,
                payload = payload,
                output_tokens = 1024,
                count_prepared_prompt = True,
            )
            assert backend.count_chat_tokens.call_count == 2
            assert backend.count_chat_tokens.call_args.kwargs["continue_final_message"] is False
            assert queue.snapshot().committed == 13024
        finally:
            lease.release()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "disabled", ["UNSLOTH_LLAMA_ADMISSION_CONTROL", "UNSLOTH_LLAMA_ADMISSION_KV_BUDGET"]
)
def test_disabled_admission_skips_tool_round_count(monkeypatch, disabled):
    monkeypatch.setenv(disabled, "0")

    async def scenario():
        backend = _backend(20)
        payload = _payload()
        reservation, _ = await inference._reserve_counted_gguf_chat(
            request = None,
            llama_backend = backend,
            payload = payload,
            messages = payload.messages,
        )
        lease = reservation.lease_nowait()
        assert lease is not None
        try:
            inference._openai_llama_admission_recost(
                reservation,
                payload.messages,
                request = None,
                llama_backend = backend,
                payload = payload,
                count_prepared_prompt = True,
            )
            backend.count_chat_tokens.assert_not_called()
        finally:
            lease.release()

    asyncio.run(scenario())


@pytest.mark.parametrize("cancel_during_count", [False, True])
def test_cancelled_tool_round_does_not_count_or_recost(cancel_during_count):
    import threading

    cancel = threading.Event()
    backend = _backend(20)
    payload = _payload()
    lease = Mock()
    reservation = SimpleNamespace(lease_nowait = lambda: lease)
    if cancel_during_count:

        def count(*args, **kwargs):
            assert kwargs["should_abort"]() is False
            cancel.set()
            assert kwargs["should_abort"]() is True
            return 20

        backend.count_chat_tokens.side_effect = count
    else:
        cancel.set()
    inference._openai_llama_admission_recost(
        reservation,
        payload.messages,
        request = None,
        llama_backend = backend,
        payload = payload,
        cancel_event = cancel,
        count_prepared_prompt = True,
    )
    assert backend.count_chat_tokens.call_count == int(cancel_during_count)
    lease.recost_waiting.assert_not_called()


def test_stop_after_native_count_failure_skips_fallback(monkeypatch):
    import threading

    httpx = _llama_httpx()
    from types import MethodType
    from core.inference.llama_cpp import LlamaCppBackend

    cancel = threading.Event()
    calls = []

    def respond(request):
        calls.append(request.url.path)
        cancel.set()
        return httpx.Response(503)

    client_type = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client_type(transport = httpx.MockTransport(respond), **kw)
    )
    backend = _backend(20)
    backend.base_url = "http://llama.test"
    backend.is_loaded = True
    backend.markup_profile = None
    backend._auth_headers = None
    backend.count_chat_tokens = MethodType(LlamaCppBackend.count_chat_tokens, backend)
    payload = _payload()
    lease = Mock()
    inference._openai_llama_admission_recost(
        SimpleNamespace(lease_nowait = lambda: lease),
        payload.messages,
        request = None,
        llama_backend = backend,
        payload = payload,
        cancel_event = cancel,
        count_prepared_prompt = True,
    )
    assert calls == ["/v1/chat/completions/input_tokens"]
    lease.recost_waiting.assert_not_called()


def test_cancel_during_stream_admission_exits_tracker(monkeypatch):
    import threading
    from starlette.requests import Request
    from .llama_backend_double import FakeLlamaCppBackend
    from models.inference import ChatCompletionRequest
    from state import active_generations

    entered = threading.Event()
    release = threading.Event()

    class Backend(FakeLlamaCppBackend):
        context_length = 30000
        base_url = "http://cancel-count-test"
        effective_parallel_slots = 3

        def _request_reasoning_kwargs(self, *args):
            return {}

        def count_chat_tokens(self, *args, **kwargs):
            entered.set()
            assert release.wait(5)
            return 20

    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: Backend())
    monkeypatch.setattr(inference, "_effective_enable_tools", lambda *a, **kw: False)
    monkeypatch.setattr(inference, "_CANCEL_REGISTRY", {})
    monkeypatch.setattr(active_generations, "_ACTIVE", {})
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "Hello"}],
        stream = True,
        enable_tools = False,
        cancel_id = "count-cancel",
        thread_id = "count-cancel",
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/chat/completions",
            "headers": [],
            "query_string": b"",
            "state": {},
        }
    )

    async def scenario():
        task = asyncio.create_task(
            inference.produce_openai_chat_completions(
                payload,
                request,
                "test-user",
                cancel_on_disconnect = True,
            )
        )
        try:

            async def wait_for_count():
                while not entered.is_set():
                    if task.done():
                        await task
                        pytest.fail("Count was never entered")
                    await asyncio.sleep(0.001)

            await asyncio.wait_for(wait_for_count(), timeout = 2)
            assert active_generations.count() == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not inference._CANCEL_REGISTRY
            assert active_generations.count() == 0
        finally:
            release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions = True)

    asyncio.run(scenario())


def _screenshot_history(calls: int) -> list[dict]:
    import base64
    import io
    import json as _json

    from PIL import Image

    from core.inference import mcp_images

    history = [{"role": "user", "content": "go"}]
    for index in range(calls):
        buffer = io.BytesIO()
        Image.new("RGB", (16 + index, 16)).save(buffer, format = "PNG")
        image = {"data": base64.b64encode(buffer.getvalue()).decode(), "mimeType": "image/png"}
        history += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{index}",
                        "type": "function",
                        "function": {"name": "computer", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"c{index}",
                "content": "ok\n" + mcp_images.SENTINEL + _json.dumps([image]),
            },
        ]
    return history


def test_a_compacting_chat_prices_and_replays_every_tool_picture():
    """#18231: a compacting GGUF chat keeps every tool picture, so admission must charge them all
    and the replay must restore them all; a non-compacting one keeps the cap."""
    history = _screenshot_history(12)
    compacting = SimpleNamespace(context_overflow = "truncate_oldest")
    strict = SimpleNamespace(context_overflow = "error")

    assert inference._mcp_replay_uncapped(compacting) is True
    assert inference._mcp_replay_uncapped(strict) is False
    _messages, uncapped = inference._openai_llama_admission_messages_for_estimate(
        history, uncapped = True
    )
    _messages, capped = inference._openai_llama_admission_messages_for_estimate(history)
    assert (uncapped, capped) == (12, inference._MCP_MAX_TOTAL_MODEL_IMAGES)


@pytest.mark.parametrize(
    ("gguf_name", "stream", "framed"),
    [
        ("Marco DeepResearch 8B", True, True),
        ("Marco DeepResearch 8B", False, False),
        ("Qwen3 8B", True, False),
    ],
    ids = ["marco-stream", "marco-json", "other-stream"],
)
def test_streamed_marco_admission_prices_the_answer_frame(gguf_name, stream, framed):
    from core.inference.llama_cpp import LlamaCppBackend
    from core.inference.marco_reasoning import _ANSWER_INSTRUCTION

    backend = _backend(30)
    backend._request_reasoning_kwargs = Mock(return_value = {"enable_thinking": True})
    backend._gguf_name = gguf_name
    backend._repair_marco_reasoning = lambda body: LlamaCppBackend._repair_marco_reasoning(
        backend, body
    )
    payload = _payload()
    payload.stream = stream

    inference._count_gguf_admission_prompt(backend, payload, payload.messages)

    counted = backend.count_chat_tokens.call_args.args[0]
    assert any(_ANSWER_INSTRUCTION in str(m.get("content")) for m in counted) is framed


def test_an_overlong_history_is_priced_from_a_newest_window(monkeypatch):
    # A window counted past the pool reserves what the whole count would, without rendering it (#21257).
    sizes = []

    def count(messages, **_kwargs):
        sizes.append(len(messages))
        return sum(len(str(m.get("content", ""))) // 4 for m in messages)

    backend = _backend(0)
    backend.count_chat_tokens = Mock(side_effect = count)
    payload = _payload()
    history = [
        {"role": "user" if index % 2 == 0 else "assistant", "content": f"t{index} " + "x" * 4000}
        for index in range(201)
    ]
    fast = inference._count_gguf_admission_prompt(backend, payload, history, prove_over_budget = True)
    assert fast > backend.context_length
    assert sizes and max(sizes) < len(history)
    sizes.clear()
    full = inference._count_gguf_admission_prompt(backend, payload, history)
    assert sizes == [len(history)] and full > backend.context_length
    budget = backend.context_length
    assert inference._openai_llama_admission_tokens(
        payload, budget = budget, capacity = 3, counted_prompt_tokens = fast
    ) == inference._openai_llama_admission_tokens(
        payload, budget = budget, capacity = 3, counted_prompt_tokens = full
    )
