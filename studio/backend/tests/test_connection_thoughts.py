# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import io
import json

import httpx
import pytest

from core.inference import external_provider as ep
from core.inference.external_provider import ExternalProviderClient
from routes import inference as inf
from starlette.requests import Request
from studio.backend.tests.test_external_auto_compaction import _Handler, _proxy, _truncations


@pytest.fixture
def server(monkeypatch):
    state = {"keeps": True, "status": 200, "asked": [], "models": ["org/m"], "loaded": "org/m"}

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json = {"data": [{"id": x} for x in state["models"]]})
        body = json.loads(request.content)
        state["asked"].append(request.url.path)
        count = 60 + state["keeps"] * sum(
            len((m.get("reasoning_content") or "").split()) for m in body["messages"]
        )
        if request.url.path.endswith("/chat/completions"):
            assert body["max_tokens"] == 1
            answer = {"usage": {"prompt_tokens": count}}
        else:
            answer = {"input_tokens": count + 5000, "breakdown": {"messages": count}}
            answer["model"] = state["loaded"]
        return httpx.Response(state["status"], json = answer)

    monkeypatch.setattr(ep, "_kept_thoughts", {})
    monkeypatch.setattr(ep, "_thought_pauses", {})
    monkeypatch.setattr(
        ep, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    return state


def _ask(
    kind,
    url = "http://127.0.0.1:8000/v1",
    api_key = "",
    **options,
):
    client = ExternalProviderClient(kind, url, api_key, **options)
    return {
        entry["id"]: entry["reasoning"]["preserve_thinking_default"]
        for entry in asyncio.run(client.served_model_capabilities())
    }


@pytest.mark.parametrize("keeps", [True, False])
def test_one_short_prompt_tells_what_the_template_keeps(server, keeps):
    server["keeps"] = keeps
    assert _ask("vllm") == _ask("vllm") == {"org/m": keeps}
    assert server["asked"] == ["/v1/chat/completions"]
    server.update(models = ["org/m:Q4_K_M", "org/other"], asked = [])
    assert _ask("unsloth_studio") == {"org/m:Q4_K_M": keeps}
    assert server["asked"] == ["/v1/chat/count_tokens"]


@pytest.mark.parametrize("kind", ["vllm", "unsloth_studio"])
def test_the_question_keeps_the_query_of_the_address(server, kind):
    assert _ask(kind, "http://127.0.0.1:8000/v1?token=key") == {"org/m": True}
    path = "/chat/completions" if kind == "vllm" else "/chat/count_tokens"
    assert server["asked"] == ["/v1" + path]


@pytest.mark.parametrize("kind", ["vllm", "unsloth_studio"])
def test_a_slow_server_is_asked_once_even_if_the_page_does_not_wait(monkeypatch, server, kind):
    post = ep._http_client.post

    async def run():
        ready = asyncio.Event()

        async def slow(*args, **kwargs):
            await ready.wait()
            return await post(*args, **kwargs)

        monkeypatch.setattr(ep._http_client, "post", slow)
        client = ExternalProviderClient(kind, "http://127.0.0.1:8000/v1", "")
        asks = [asyncio.create_task(client.served_model_capabilities()) for _ in range(4)]
        await asyncio.sleep(0.05)
        asks.pop(0).cancel()
        ready.set()
        return await asyncio.gather(*asks)

    answers = asyncio.run(run())
    assert len(server["asked"]) == 1 and not ep._thought_questions
    assert [a[0]["reasoning"]["preserve_thinking_default"] for a in answers] == [True] * 3


def test_the_answer_reaches_the_page(server):
    from auth.authentication import authenticated_via_api_key, get_current_subject
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from routes import providers

    app = FastAPI()
    app.include_router(providers.router)
    app.dependency_overrides[get_current_subject] = lambda: "unsloth"
    app.dependency_overrides[authenticated_via_api_key] = lambda: False
    with TestClient(app) as client:
        [entry] = client.post(
            "/model-capabilities",
            json = {"provider_type": "vllm", "base_url": "http://127.0.0.1:8000/v1"},
        ).json()
    assert entry["reasoning"]["preserve_thinking_default"] is True


def test_a_server_that_may_bill_or_serves_two_models_is_not_asked(server):
    assert _ask("vllm", "https://vllm.example.com/v1", "key") == {}
    headers = {"X-Gateway-Token": "key"}
    assert _ask("vllm", "https://vllm.example.com/v1", extra_headers = headers) == {}
    assert _ask("vllm", "https://vllm.example.com/v1?token=key") == {}
    server["models"] = ["a", "b"]
    assert _ask("vllm") == {}
    assert server["asked"] == []


@pytest.mark.parametrize("kind", ["vllm", "unsloth_studio"])
def test_a_server_that_fails_is_left_alone_for_a_while(server, kind):
    def pause_over():
        [(key, (_, pause))] = ep._thought_pauses.items()
        ep._thought_pauses[key] = 0.0, pause
        return pause

    server["status"] = 503
    for failures, pause in enumerate([60, 120, 240, 480, 900, 900], 1):
        with pytest.raises(httpx.HTTPStatusError):
            _ask(kind)
        assert _ask(kind) == {} and len(server["asked"]) == failures
        assert pause_over() == pause
    server["status"] = 200
    assert _ask(kind) == {"org/m": True}
    assert not ep._thought_pauses


@pytest.mark.parametrize("kind", ["vllm", "unsloth_studio"])
def test_an_answer_without_a_length_counts_as_a_failure(monkeypatch, server, kind):
    post = ep._http_client.post

    async def bare(*args, **kwargs):
        await post(*args, **kwargs)
        return httpx.Response(200, json = {}, request = httpx.Request("POST", args[0]))

    monkeypatch.setattr(ep._http_client, "post", bare)
    with pytest.raises(ValueError):
        _ask(kind)
    assert _ask(kind) == {} and len(server["asked"]) == 1


def _chat(turns, words, thought):
    chat = []
    for turn in range(turns):
        chat += [
            {"role": "user", "content": f"question {turn} " + "word " * words},
            {
                "role": "assistant",
                "content": f"answer {turn} " + "word " * words,
                "reasoning_content": f"thought {turn} " + "word " * thought,
            },
        ]
    return [*chat, {"role": "user", "content": "latest question"}]


@pytest.fixture(autouse = True)
def from_the_page(monkeypatch):
    async def connected(self):
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    monkeypatch.setattr(inf, "_ui_stream_events_enabled", lambda request: True)


def _send(
    chat,
    keep,
    kind = "vllm",
    window = 8_000,
    **fields,
):
    chunks, sent = _proxy(
        kind,
        chat,
        preserve_thinking = keep,
        **({"context_window": window} if window else {}),
        **fields,
    )
    thoughts = sum("reasoning_content" in m for m in sent["messages"])
    sent["messages"] = [
        {k: v for k, v in m.items() if not k.startswith("reasoning")} for m in sent["messages"]
    ]
    kwargs = sent.get("chat_template_kwargs") or sent
    return sent["messages"], thoughts, kwargs.get("preserve_thinking"), _truncations(chunks)


@pytest.mark.parametrize("kind", ["vllm", "unsloth_studio", "llama_cpp"])
@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"context_overflow": "truncate_oldest", "compaction_threshold": 6_000},
        {"context_overflow": "truncate_oldest", "compaction_threshold": 2_500},
        {"context_overflow": "truncate_oldest", "compaction_threshold": 6_000, "max_tokens": 4_000},
    ],
)
@pytest.mark.parametrize("turns", [1, 4, 12])
def test_no_message_leaves_earlier_than_without_the_thoughts(kind, fields, turns):
    chat = _chat(turns, 80, 300)
    messages, thoughts, keep, cut = _send(chat, True, kind, **fields)
    bare = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in chat]
    main_messages, none, off, main_cut = _send(bare, False, kind, **fields)
    assert messages == main_messages and (none, off) == (0, False)
    assert [c["dropped_messages"] for c in cut] == [c["dropped_messages"] for c in main_cut]
    assert (thoughts, keep) in ((turns, True), (0, False))
    assert not (cut and thoughts)
    if turns in (1, 12):
        assert keep is (turns == 1)


def test_an_unknown_window_gets_no_thoughts():
    assert _send(_chat(1, 5, 5), True, window = None)[1:3] == (0, False)


@pytest.mark.parametrize("overflow, kept", [(None, 12), ("truncate_oldest", 0)])
def test_a_caller_who_asks_for_them_gets_them_unless_the_chat_rolls(monkeypatch, overflow, kept):
    monkeypatch.setattr(inf, "_ui_stream_events_enabled", lambda request: False)
    assert _send(_chat(12, 80, 300), True, context_overflow = overflow)[1] == kept


def test_a_tool_run_lets_them_go_once_it_passes_the_half(monkeypatch):
    from core.inference import studio_tool_loop

    bodies = []

    class Calls(_Handler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            self.server.recorded.append(body)
            call = {"name": "python", "arguments": json.dumps({"code": f"print({len(bodies)})"})}
            delta = {"reasoning_content": f"step {len(bodies)}"}
            if len(bodies) < 6:
                delta["tool_calls"] = [
                    {"index": 0, "id": f"c{len(bodies)}", "type": "function", "function": call}
                ]
            else:
                delta["content"] = "done"
            end = {"delta": {}, "finish_reason": "tool_calls" if len(bodies) < 6 else "stop"}
            raw = "".join(
                f"data: {json.dumps({'choices': [{'index': 0, **choice}]})}\n\n"
                for choice in ({"delta": delta}, end)
            )
            raw = (raw + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    monkeypatch.setattr(studio_tool_loop, "execute_tool", lambda *a, **k: "result " * 400)
    _proxy(
        "vllm",
        _chat(2, 50, 300),
        handler = Calls,
        preserve_thinking = True,
        context_window = 8_000,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
    )
    earlier = [
        sum((m.get("reasoning_content") or "").startswith("thought") for m in b["messages"])
        for b in bodies
    ]
    keep = [b["chat_template_kwargs"]["preserve_thinking"] for b in bodies]
    assert len(bodies) == 6 and earlier[0] == 2 and earlier[-1] == 0
    assert earlier == sorted(earlier, reverse = True) and set(earlier) == {0, 2}
    assert keep == [n == 2 for n in earlier]
    assert sum("step" in (m.get("reasoning_content") or "") for m in bodies[-1]["messages"]) == 5


@pytest.mark.parametrize(
    "tools", [{}, {"enable_tools": True, "enabled_tools": ["python"], "permission_mode": "off"}]
)
@pytest.mark.parametrize("rolls", [False, True])
@pytest.mark.parametrize("refusals", [1, 2])
def test_a_refused_prompt_loses_its_thoughts_before_any_message(tools, rolls, refusals):
    bodies = []

    class Refuses(_Handler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            bodies.append(json.loads(raw))
            if len(bodies) > refusals:
                self.rfile = io.BytesIO(raw)
                return super().do_POST()
            self.server.recorded.append(bodies[-1])
            error = "This model's maximum context length is 1000 tokens."
            raw = json.dumps({"error": {"message": error, "code": 400}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    fields = {"preserve_thinking": True, "context_window": 8_000, "handler": Refuses, **tools}
    if rolls:
        fields |= {"context_overflow": "truncate_oldest", "compaction_threshold": 7_000}
    _proxy("vllm", _chat(4, 20, 100), **fields)
    # A second refusal compacts, which can take a summary call; without auto-compact it stands.
    assert len(bodies) == 2 or (refusals == 2 and rolls and len(bodies) > 2)
    first, second = bodies[0]["messages"], bodies[1]["messages"]
    assert sum("reasoning_content" in m for m in first) == 4
    assert second == [
        {k: v for k, v in m.items() if k not in ("reasoning", "reasoning_content")} for m in first
    ]
    assert [b["chat_template_kwargs"]["preserve_thinking"] for b in bodies[:2]] == [True, False]
    if refusals == 2 and rolls:
        assert "question 0" not in json.dumps(bodies[-1]["messages"][-1:])
        assert len(bodies[-1]["messages"]) < len(first)
