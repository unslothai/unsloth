# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import asyncio
import json
import re
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import test_sf_client_tools_passthrough as route_test
import test_usage_cap as cap_test
from core.inference import usage_cap
from core.inference.api_monitor import ApiMonitor
from core.inference.managed_engine import ManagedEngine
from core.inference.orchestrator import InferenceOrchestrator
from routes import inference as api

FLAGS = {
    "supports_reasoning": True,
    "reasoning_style": "enable_thinking",
    "reasoning_always_on": False,
    "supports_preserve_thinking": False,
}
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def _delta(finish = None, **delta):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class Engine:
    """A vLLM stand-in on the test's own event loop, so every extra thread is Studio's."""

    def __init__(self, reply):
        self.reply, self.chats, self.hung_up = reply, [], asyncio.Event()

    async def _serve(self, reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        body = json.loads(
            await reader.readexactly(int(re.search(rb"content-length: (\d+)", head, re.I)[1]))
        )
        try:
            if b"/tokenize" in head:
                self._answer(writer, 200, {"count": 7})
            else:
                self.chats.append(body)
                await self.reply(self, body, writer)
                await writer.drain()
        finally:
            writer.close()

    def _answer(self, writer, status, body):
        data = json.dumps(body).encode()
        writer.write(
            f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode()
            + data
        )

    def send(self, writer, *events):
        for event in events:
            writer.write(b"data: " + json.dumps(event).encode() + b"\n\n")

    def begin(self, writer):
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
        )


@asynccontextmanager
async def _studio(
    monkeypatch,
    reply,
    name = "vllm",
):
    engine = Engine(reply)
    server = await asyncio.start_server(engine._serve, "127.0.0.1", 0)
    managed = ManagedEngine(name)
    managed.base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    managed.model, managed.context, managed.reasoning_parser = "m", 4096, "qwen3"
    backend = InferenceOrchestrator()
    backend._managed_engine, backend.active_model_name = managed, "m"
    backend.models = {"m": {"engine": name, "context_length": 4096, "reasoning_flags": FLAGS}}
    monkeypatch.setattr(api, "api_monitor", ApiMonitor(max_entries = 8))
    monkeypatch.setattr(api, "get_llama_cpp_backend", route_test._llama_stub)
    monkeypatch.setattr(api, "get_inference_backend", lambda: backend)
    try:
        yield engine
    finally:
        server.close()


async def _chat(**fields):
    fields = {"enable_tools": False, **fields}
    response = await api.openai_chat_completions(
        route_test._request(**fields), route_test._Request(), "u"
    )
    if not fields.get("stream"):
        return json.loads(response.body)
    text = "".join([chunk async for chunk in response.body_iterator])
    return [
        json.loads(line[5:])
        for line in text.split("\n")
        if line.startswith("data:") and line[5:].strip() != "[DONE]"
    ]


def test_every_whole_reply_is_written_at_once(monkeypatch):
    # asyncio's own pool stops at 32 threads, so more chats than that used to wait in line.
    chats = 40

    async def reply(engine, body, writer):
        if len(engine.chats) == chats:
            everyone.set()
        await everyone.wait()
        engine.begin(writer)
        engine.send(writer, _delta(content = "hi"), _delta("stop"), {"choices": [], "usage": USAGE})

    async def run():
        async with _studio(monkeypatch, reply) as engine:
            replies = asyncio.gather(*(_chat() for _ in range(chats)))
            try:
                return await asyncio.wait_for(asyncio.shield(replies), 20)
            except asyncio.TimeoutError:
                return len(engine.chats)
            finally:
                everyone.set()
                await replies

    everyone = asyncio.Event()
    replies = asyncio.run(run())
    assert isinstance(replies, list), f"only {replies} of {chats} reached the engine"
    assert {r["choices"][0]["message"]["content"] for r in replies} == {"hi"}


def test_a_streamed_chat_costs_no_thread(monkeypatch):
    chats = 16

    async def reply(engine, body, writer):
        engine.begin(writer)
        engine.send(writer, _delta(content = "hi"))
        await writer.drain()
        if len(engine.chats) == chats:
            await asyncio.sleep(0.2)
            seen.append(
                sum(t.name.startswith(("studio-gen", "Thread-")) for t in threading.enumerate())
            )
            everyone.set()
        await everyone.wait()
        engine.send(writer, _delta("stop"))

    async def run():
        async with _studio(monkeypatch, reply):
            return await asyncio.gather(*(_chat(stream = True) for _ in range(chats)))

    everyone, seen = asyncio.Event(), []
    assert len(asyncio.run(run())) == chats
    assert seen[0] < chats


async def _thinks(engine, body, writer):
    engine.begin(writer)
    engine.send(
        writer,
        _delta(role = "assistant", content = ""),
        _delta(reasoning = "Let me "),
        _delta(reasoning = "see."),
        _delta(content = "\n\nFour"),
        _delta("length", content = "."),
        {"choices": [], "usage": USAGE},
    )


def _joined(events, key):
    return "".join(
        choice["delta"].get(key) or "" for event in events for choice in event.get("choices") or ()
    )


@pytest.mark.parametrize("name", ["vllm", "sglang"])
def test_thinking_usage_and_finish_reach_both_kinds_of_client(monkeypatch, name):
    async def run():
        async with _studio(monkeypatch, _thinks, name) as engine:
            fields = {"enable_thinking": True, "seed": 5, "max_tokens": 5000}
            whole = await _chat(**fields)
            streamed = await _chat(stream = True, stream_options = {"include_usage": True}, **fields)
            return engine, whole, streamed

    engine, whole, streamed = asyncio.run(run())
    message = whole["choices"][0]["message"]
    assert (message["reasoning_content"], message["content"]) == ("Let me see.", "Four.")
    assert whole["choices"][0]["finish_reason"] == "length"
    assert _joined(streamed, "reasoning_content") == "Let me see."
    assert _joined(streamed, "content") == "Four."
    assert [
        choice["finish_reason"]
        for event in streamed
        for choice in event.get("choices") or ()
        if choice.get("finish_reason")
    ] == ["length"]
    usage = next(event["usage"] for event in streamed if event.get("usage"))
    for counted in (whole["usage"], usage):
        assert (counted["prompt_tokens"], counted["completion_tokens"]) == (7, 3)
    for body in engine.chats:
        assert body["seed"] == 5
        assert body["chat_template_kwargs"]["enable_thinking"] is True


@pytest.mark.parametrize("stream", [False, True])
def test_stop_before_the_first_word_hangs_up_on_the_engine(monkeypatch, stream):
    async def reply(engine, body, writer):
        engine.begin(writer)
        await writer.drain()
        started.set()
        while not writer.is_closing():
            engine.send(writer, {"choices": []})
            try:
                await writer.drain()
            except ConnectionError:
                break
            await asyncio.sleep(0.02)
        engine.hung_up.set()

    async def run():
        async with _studio(monkeypatch, reply) as engine:
            chat = asyncio.create_task(_chat(stream = stream, cancel_id = "stop-me"))
            await started.wait()
            api._cancel_by_cancel_id_or_stash("stop-me")
            result = await asyncio.wait_for(chat, 5)
            await asyncio.wait_for(engine.hung_up.wait(), 5)
            return result

    started = asyncio.Event()
    result = asyncio.run(run())
    if not stream:
        assert result["choices"][0]["message"]["content"] == ""


@pytest.mark.parametrize("stream", [False, True])
def test_the_engine_refusing_a_request_reaches_the_client(monkeypatch, stream):
    from fastapi import HTTPException

    async def reply(engine, body, writer):
        engine._answer(writer, 400, {"error": {"message": "top_k must be 5", "code": 400}})

    async def run():
        async with _studio(monkeypatch, reply):
            return await _chat(stream = stream)

    if stream:
        error = next(e["error"] for e in asyncio.run(run()) if "error" in e)
        assert "top_k must be 5" in error["message"]
    else:
        with pytest.raises(HTTPException) as refusal:
            asyncio.run(run())
        assert refusal.value.status_code == 400
        assert "top_k must be 5" in json.dumps(refusal.value.detail)


@pytest.mark.parametrize("stream", [False, True])
def test_a_reply_that_breaks_off_is_an_error(monkeypatch, stream):
    from fastapi import HTTPException

    async def reply(engine, body, writer):
        engine.begin(writer)
        engine.send(writer, _delta(content = "hi"), {"error": {"message": "died", "code": 500}})

    async def run():
        async with _studio(monkeypatch, reply):
            return await _chat(stream = stream)

    if stream:
        assert any("error" in event for event in asyncio.run(run()))
    else:
        with pytest.raises(HTTPException) as failure:
            asyncio.run(run())
        assert failure.value.status_code == 500


def test_legacy_stream_keeps_sampling_defaults(monkeypatch):
    async def run():
        async with _studio(monkeypatch, _thinks) as engine:
            request = api.GenerateRequest(messages = [{"role": "user", "content": "Hi"}])
            reply = await api.generate_stream(request, route_test._Request(), "u")
            chunks = [chunk async for chunk in reply.body_iterator]
            assert "Four." in chunks[-2]
            assert engine.chats[0]["frequency_penalty"] == 0.0

    asyncio.run(run())


def test_cancel_keeps_generation_tracked_until_token_count_finishes(monkeypatch):
    async def run():
        async with _studio(monkeypatch, _thinks) as engine:
            loop = asyncio.get_running_loop()
            counting, release = asyncio.Event(), threading.Event()

            def count(*args, **kwargs):
                loop.call_soon_threadsafe(counting.set)
                release.wait(10)
                return 7, None

            monkeypatch.setattr(ManagedEngine, "count_tokens", count)
            chat = asyncio.create_task(_chat(max_tokens = 32, cancel_id = "counting"))
            try:
                await asyncio.wait_for(counting.wait(), 5)
                chat.cancel()
                await asyncio.wait([chat], timeout = 0.2)
                assert api._account_cancel_key("counting") in api._CANCEL_REGISTRY
            finally:
                release.set()
                await asyncio.gather(chat, return_exceptions = True)
            assert chat.cancelled() and not engine.chats
            assert api._account_cancel_key("counting") not in api._CANCEL_REGISTRY

    asyncio.run(run())


def test_each_choice_gets_its_own_seed(monkeypatch):
    async def run():
        async with _studio(monkeypatch, _thinks) as engine:
            return await _chat(n = 3, seed = 5), engine

    whole, engine = asyncio.run(run())
    assert [c["message"]["content"] for c in whole["choices"]] == ["Four."] * 3
    assert whole["usage"]["completion_tokens"] == 9
    assert len({body["seed"] for body in engine.chats}) == 3


@pytest.mark.parametrize("stream", [False, True])
def test_a_resumed_reply_joins_without_a_second_space(monkeypatch, stream):
    async def reply(engine, body, writer):
        engine.begin(writer)
        engine.send(writer, _delta(content = " three"), _delta("stop", content = ", four"))

    async def run():
        async with _studio(monkeypatch, reply):
            return await _chat(
                stream = stream,
                messages = [
                    {"role": "user", "content": "Count to four."},
                    {"role": "assistant", "content": "one, two, "},
                ],
                continue_final_message = True,
            )

    reply_seen = asyncio.run(run())
    text = (
        _joined(reply_seen, "content") if stream else reply_seen["choices"][0]["message"]["content"]
    )
    assert text == "three, four"


def test_prompt_progress_of_a_server_engine_is_still_reported(monkeypatch):
    progress = {"total": 8192, "cache": 0, "processed": 2048, "time_ms": 500}

    async def reply(engine, body, writer):
        engine.begin(writer)
        engine.send(writer, {**_delta(), "prompt_progress": progress}, _delta(content = "hi"))

    async def run():
        async with _studio(monkeypatch, reply, "strata") as engine:
            replies = api.get_inference_backend().stream_managed_chat(
                messages = [{"role": "user", "content": "hi"}], perf_callback = samples.append
            )
            return [text async for text in replies], engine

    samples = []
    replies, engine = asyncio.run(run())
    assert replies == ["hi"] and engine.chats[0]["return_progress"] is True
    assert [sample["prompt_progress"]["processed"] for sample in samples] == [2048]


@pytest.mark.parametrize("stream", [False, True])
def test_the_token_limit_counts_the_reply_once(monkeypatch, stream):
    monkeypatch.setattr(usage_cap, "_off_until", {})
    monkeypatch.setattr(usage_cap, "_limited", set())
    cap_test.limit(1000)

    async def run():
        async with _studio(monkeypatch, _thinks):
            await _chat(stream = stream)

    asyncio.run(run())
    assert cap_test.used() == USAGE["total_tokens"]
