# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
from types import SimpleNamespace

import pytest

from .test_connection_model_routes import (  # noqa: F401
    CONNECTION_MODEL,
    TOOL,
    FakeExternalClient,
    _sse,
    v1,
)

HERMES = 'I will read it.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.txt"}}\n</tool_call>'
REHEARSED = (
    '<think>maybe <tool_call>\n{"name": "Read", "arguments": {"file_path": "draft.txt"}}\n'
    "</tool_call> no</think>Nothing to read."
)
MISTRAL_REHEARSED = (
    '[THINK]maybe [TOOL_CALLS]Read[ARGS]{"file_path": "draft.txt"} no[/THINK]Nothing to read.'
)
CHAT_TOOL = {
    "type": "function",
    "function": {"name": "Read", "description": "Read a file", "parameters": TOOL["input_schema"]},
}
RESPONSES_TOOL = {"type": "function", "name": "Read", "parameters": TOOL["input_schema"]}
MESSAGES = [{"role": "user", "content": "read a.txt"}]
EFFORT_TEMPLATE = "{% if add_generation_prompt and reasoning_effort == 'high' %}<think>{% endif %}"
MESSAGE_THINK_TEMPLATE = (
    "{% if add_generation_prompt and '/think' in messages[-1].content %}<think>{% endif %}"
)
GENERATION_TEMPLATE = (
    "{% for message in messages %}{% if message.role == 'assistant' %}"
    "{% generation %}{{ message.content }}{% endgeneration %}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<think></think>{% endif %}"
)
JSON_TEMPLATE = (
    "{{ messages[-1].content | tojson(ensure_ascii=False, sort_keys=True, separators=[',', ':']) }}"
    "{% if add_generation_prompt %}<think></think>{% endif %}"
)


@pytest.fixture()
def serve(v1, monkeypatch):
    import routes.inference as inf

    monkeypatch.setattr(
        inf,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = False, context_length = None, model_identifier = None),
    )

    def install(
        text,
        step = 7,
        native_deltas = (),
    ):
        def stream(self, **kwargs):
            FakeExternalClient.calls[-1]["stream"] = kwargs

            async def gen():
                if on_prompt := kwargs.get("on_prompt"):
                    from core.inference.external_provider import custom_reasoning_fields
                    fields = custom_reasoning_fields(
                        getattr(self, "reasoning_config", None),
                        kwargs.get("enable_thinking"),
                        kwargs.get("reasoning_effort"),
                    )
                    on_prompt(
                        {"messages": kwargs["messages"], "tools": kwargs.get("tools"), **fields}
                    )
                for start in range(0, len(text), step):
                    delta = {"content": text[start : start + step]}
                    yield "data: " + json.dumps(
                        {"id": "up-1", "choices": [{"index": 0, "delta": delta}]}
                    )
                for call in native_deltas:
                    yield "data: " + json.dumps(
                        {"id": "up-1", "choices": [{"index": 0, "delta": {"tool_calls": [call]}}]}
                    )
                yield "data: " + json.dumps(
                    {"id": "up-1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                )
                yield "data: " + json.dumps(
                    {"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
                )
                yield "data: [DONE]"

            return gen()

        monkeypatch.setattr(FakeExternalClient, "stream_chat_completion", stream)
        return v1

    return install


def _chat(client, **overrides):
    body = {"model": CONNECTION_MODEL, "messages": MESSAGES, "tools": [CHAT_TOOL], **overrides}
    return client.post("/v1/chat/completions", json = body)


def _stream_calls(text):
    chunks = [c for c in _sse(text.replace("[DONE]", "{}")) if c.get("choices")]
    deltas = [c["choices"][0]["delta"] for c in chunks]
    content = "".join(d.get("content") or "" for d in deltas)
    calls = [call for d in deltas for call in d.get("tool_calls") or ()]
    finish = [
        c["choices"][0].get("finish_reason") for c in chunks if c["choices"][0].get("finish_reason")
    ]
    return content, calls, finish, chunks


def test_streamed_chat_gets_a_structured_call(serve):
    resp = _chat(serve(HERMES), stream = True)

    assert resp.status_code == 200, resp.text
    content, calls, finish, chunks = _stream_calls(resp.text)
    assert "<tool_call>" not in content and content.strip() == "I will read it."
    assert [call["function"]["name"] for call in calls] == ["Read"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"file_path": "a.txt"}
    assert finish == ["tool_calls"]
    assert {c["id"] for c in chunks} == {"up-1"}


def test_non_streamed_chat_gets_a_structured_call(serve):
    resp = _chat(serve(HERMES))

    assert resp.status_code == 200, resp.text
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "Read"
    assert "<tool_call>" not in (choice["message"].get("content") or "")


@pytest.mark.parametrize("stream", [True, False])
def test_claude_code_gets_a_tool_use_block(serve, stream):
    resp = serve(HERMES).post(
        "/v1/messages",
        json = {
            "model": CONNECTION_MODEL,
            "max_tokens": 64,
            "stream": stream,
            "messages": MESSAGES,
            "tools": [TOOL],
        },
    )

    assert resp.status_code == 200, resp.text
    assert '"tool_use"' in resp.text and "<tool_call>" not in resp.text
    assert "a.txt" in resp.text


@pytest.mark.parametrize("stream", [True, False])
def test_codex_still_gets_one_function_call(serve, stream):
    resp = serve(HERMES).post(
        "/v1/responses",
        json = {
            "model": CONNECTION_MODEL,
            "stream": stream,
            "input": "read a.txt",
            "tools": [RESPONSES_TOOL],
        },
    )

    assert resp.status_code == 200, resp.text
    body = resp.text if stream else json.dumps(resp.json()["output"])
    assert "<tool_call>" not in body
    calls = (
        [
            e["item"]
            for e in _sse(resp.text)
            if e["type"] == "response.output_item.done" and e["item"]["type"] == "function_call"
        ]
        if stream
        else [item for item in resp.json()["output"] if item["type"] == "function_call"]
    )
    assert [call["name"] for call in calls] == ["Read"]


@pytest.mark.parametrize("text", [REHEARSED, MISTRAL_REHEARSED])
def test_a_call_rehearsed_in_thinking_stays_text(serve, text):
    resp = _chat(serve(text), stream = True, enable_thinking = False)

    content, calls, finish, _ = _stream_calls(resp.text)
    assert calls == []
    assert finish == ["stop"]
    assert "draft.txt" in content and content.endswith("Nothing to read.")


@pytest.mark.parametrize("prefilled", [False, True])
def test_a_gemma_thought_does_not_dispatch_a_rehearsed_call(serve, monkeypatch, prefilled):
    opener = "<|channel>thought"

    async def served_engine(self, model):
        template = "{% if add_generation_prompt %}" + opener + "\n{% endif %}"
        return None, template if prefilled else None

    monkeypatch.setattr(FakeExternalClient, "served_engine", served_engine)
    body = 'Maybe <|tool_call>call:Read{file_path:<|"|>draft.txt<|"|>}<tool_call|> but no.'
    text = ("" if prefilled else opener + "\n") + body + "<channel|>Nothing to read."
    response = _chat(serve(text), stream = True, parallel_tool_calls = False)
    content, calls, finish, _ = _stream_calls(response.text)
    assert calls == [] and finish == ["stop"]
    assert content == text


@pytest.mark.parametrize(
    "provider_type, opener, closer, template_header",
    [
        ("custom", "<think>", "</think>", ""),
        ("custom", "<think>", "</think>", "{{ strftime_now('%Y') }}"),
        ("llama_cpp", "<think>", "</think>", "{{ strftime_now('%Y') }}"),
        ("custom", "[THINK]", "[/THINK]", ""),
    ],
)
def test_a_prefilled_thought_cannot_use_the_only_tool_slot(
    serve, monkeypatch, provider_type, opener, closer, template_header
):
    import routes.inference as inf

    template = template_header + "{% if add_generation_prompt %}" + opener + "\n{% endif %}"

    async def served_engine(self, model):
        return None, template

    async def served_chat_template(self, model):
        return template

    row = inf.providers_db.get_provider("c1")
    monkeypatch.setattr(
        inf.providers_db, "get_provider", lambda pid: {**row, "provider_type": provider_type}
    )
    monkeypatch.setattr(FakeExternalClient, "served_engine", served_engine)
    monkeypatch.setattr(FakeExternalClient, "served_chat_template", served_chat_template)
    draft = REHEARSED.removeprefix("<think>").split("</think>", 1)[0]
    text = draft + closer + HERMES
    response = _chat(serve(text), stream = True, parallel_tool_calls = False)

    assert response.status_code == 200
    content, calls, finish, _ = _stream_calls(response.text)
    assert "draft.txt" in content
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [{"file_path": "a.txt"}]
    assert finish == ["tool_calls"]


@pytest.mark.parametrize("template", [MESSAGE_THINK_TEMPLATE, GENERATION_TEMPLATE, JSON_TEMPLATE])
def test_upstream_tool_healing_uses_the_rendered_generation_prompt(serve, monkeypatch, template):
    async def served_engine(self, model):
        return None, template

    monkeypatch.setattr(FakeExternalClient, "served_engine", served_engine)
    messages = [{"role": "user", "content": "/think read a.txt"}]
    draft = REHEARSED.removeprefix("<think>").split("</think>", 1)[0]
    upstream = draft + "</think>" + HERMES if template == MESSAGE_THINK_TEMPLATE else HERMES
    response = _chat(serve(upstream), stream = True, parallel_tool_calls = False, messages = messages)
    content, calls, finish, _ = _stream_calls(response.text)
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [{"file_path": "a.txt"}]
    assert finish == ["tool_calls"]
    assert ("draft.txt" in content) == (template == MESSAGE_THINK_TEMPLATE)


def test_healed_tool_id_does_not_collide_with_streamed_native_id(serve):
    native = {
        "index": 0,
        "id": "call_0",
        "type": "function",
        "function": {"name": "Read", "arguments": '{"file_path":'},
    }
    continuation = {"index": 0, "function": {"arguments": '"b.txt"}'}}
    response = _chat(serve(HERMES, native_deltas = (native, continuation)), stream = True)

    assert response.status_code == 200
    _, calls, _, _ = _stream_calls(response.text)
    healed, native, continuation = calls
    assert [call["index"] for call in calls] == [0, 1, 1]
    assert native["id"] == "call_0" and healed["id"] != native["id"]
    assert json.loads(native["function"]["arguments"] + continuation["function"]["arguments"]) == {
        "file_path": "b.txt"
    }


@pytest.mark.parametrize("style", ["chat_template_kwargs.enable_thinking", "thinking", "reasoning"])
@pytest.mark.parametrize("toggle", [None, False])
def test_custom_template_default_protects_the_only_tool_slot(serve, monkeypatch, style, toggle):
    async def served_engine(self, model):
        return None, "{% if add_generation_prompt and enable_thinking %}<think>\n{% endif %}"

    config = {"enabled": True, "style": style}
    monkeypatch.setattr(FakeExternalClient, "reasoning_config", config, raising = False)
    monkeypatch.setattr(FakeExternalClient, "served_engine", served_engine)
    thought = REHEARSED.removeprefix("<think>").removesuffix("Nothing to read.")
    text = (thought if toggle is None else "") + HERMES
    response = _chat(serve(text), stream = True, parallel_tool_calls = False, enable_thinking = toggle)

    assert response.status_code == 200
    content, calls, finish, _ = _stream_calls(response.text)
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [{"file_path": "a.txt"}]
    assert ("draft.txt" in content) == (toggle is None)
    assert finish == ["tool_calls"]


def test_a_template_with_the_runtime_clock_heals_a_tool_call_with_thinking_off(serve, monkeypatch):
    import routes.inference as inf

    async def served_chat_template(self, model):
        return "{{ strftime_now('%Y') }}{% if add_generation_prompt and enable_thinking %}<think>{% endif %}"

    row = inf.providers_db.get_provider("c1")
    monkeypatch.setattr(
        inf.providers_db, "get_provider", lambda pid: {**row, "provider_type": "llama_cpp"}
    )
    monkeypatch.setattr(FakeExternalClient, "served_chat_template", served_chat_template)
    response = _chat(serve(HERMES), stream = True, enable_thinking = False)
    assert response.status_code == 200, response.text
    _, calls, finish, _ = _stream_calls(response.text)
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [{"file_path": "a.txt"}]
    assert finish == ["tool_calls"]


@pytest.mark.parametrize("template_kind", ["unavailable", "unrenderable", "known", "unclosed"])
def test_external_vllm_never_promotes_a_prefilled_draft(serve, monkeypatch, template_kind):
    import routes.inference as inf

    async def served_chat_template(self, model):
        if template_kind in ("unavailable", "unclosed"):
            return None
        if template_kind == "unrenderable":
            return "{{ unavailable_template_helper() }}<think>"
        return "{% if add_generation_prompt %}<think>\n{% endif %}"

    row = inf.providers_db.get_provider("c1")
    monkeypatch.setattr(
        inf.providers_db, "get_provider", lambda pid: {**row, "provider_type": "vllm"}
    )
    monkeypatch.setattr(
        FakeExternalClient, "served_chat_template", served_chat_template, raising = False
    )
    draft = REHEARSED.removeprefix("<think>").split("</think>", 1)[0]
    heals = template_kind != "unclosed"
    text = draft + "</think>" + HERMES if heals else draft
    response = _chat(serve(text), stream = True, parallel_tool_calls = False)

    assert response.status_code == 200
    content, calls, finish, _ = _stream_calls(response.text)
    assert "draft.txt" in content
    assert [json.loads(call["function"]["arguments"]) for call in calls] == (
        [{"file_path": "a.txt"}] if heals else []
    )
    assert finish == (["tool_calls"] if heals else ["stop"])


@pytest.mark.parametrize(
    "provider,requested,expected",
    [
        ("vllm", "high", "high"),
        ("llama_cpp", "xhigh", "high"),
        ("custom", "high", "high"),
        ("vllm", "xhigh", None),
    ],
)
def test_healing_uses_the_effort_sent_in_the_external_request(
    v1, monkeypatch, provider, requested, expected
):
    import httpx
    from core.inference import external_provider as upstream
    from routes import inference as inf

    row = inf.providers_db.get_provider("c1")
    contract = {"enabled": True, "style": "reasoning_effort"} if provider == "custom" else None
    monkeypatch.setattr(
        inf.providers_db,
        "get_provider",
        lambda pid: {**row, "provider_type": provider, "reasoning_config": contract},
    )
    monkeypatch.setattr(inf, "ExternalProviderClient", upstream.ExternalProviderClient)
    for cache in (
        "_served_engines",
        "_served_health",
        "_served_templates",
        "_served_versions",
        "_served_windows",
    ):
        monkeypatch.setattr(upstream, cache, {})
    sent = []

    async def handle(request):
        if request.method == "GET":
            if request.url.path in ("/props", "/tokenizer_info"):
                return httpx.Response(200, json = {"chat_template": EFFORT_TEMPLATE})
            if request.url.path == "/version":
                return httpx.Response(200, json = {"version": "0.20.0"})
            return httpx.Response(404)
        sent.append(json.loads(request.content).get("reasoning_effort"))
        draft = REHEARSED.removeprefix("<think>").split("</think>", 1)[0] + "</think>"
        text = (draft if sent[-1] == "high" else "") + HERMES
        chunks = [
            {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": "stop"}]},
        ]
        return httpx.Response(
            200,
            text = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n",
        )

    monkeypatch.setattr(
        upstream, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handle))
    )
    response = _chat(v1, stream = True, reasoning_effort = requested, parallel_tool_calls = False)
    assert response.status_code == 200, response.text
    assert sent == [expected]
    content, calls, _, _ = _stream_calls(response.text)
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [{"file_path": "a.txt"}]
    assert ("draft.txt" in content) == (expected == "high")


@pytest.mark.parametrize("thinking_alias", [False, True])
def test_healing_probes_the_sanitized_external_request(v1, monkeypatch, thinking_alias):
    import httpx

    from core.inference import external_provider as upstream
    from routes import inference as inf

    template = MESSAGE_THINK_TEMPLATE.replace("/think", "<think>")
    if thinking_alias:
        template = "{% if add_generation_prompt and thinking | default(false) %}<think>{% endif %}"
    row = inf.providers_db.get_provider("c1")
    monkeypatch.setattr(
        inf.providers_db, "get_provider", lambda pid: {**row, "provider_type": "vllm"}
    )
    monkeypatch.setattr(inf, "ExternalProviderClient", upstream.ExternalProviderClient)
    for cache in (
        "_served_engines",
        "_served_health",
        "_served_templates",
        "_served_versions",
        "_served_windows",
    ):
        monkeypatch.setattr(upstream, cache, {})
    sent = []

    async def handle(request):
        if request.method == "GET":
            if request.url.path in ("/props", "/tokenizer_info"):
                return httpx.Response(200, json = {"chat_template": template})
            return httpx.Response(404)
        sent.append(json.loads(request.content))
        chunk = {"choices": [{"delta": {"content": HERMES}, "finish_reason": "stop"}]}
        return httpx.Response(200, text = "data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")

    monkeypatch.setattr(
        upstream, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handle))
    )
    response = _chat(
        v1,
        stream = True,
        messages = [{"role": "user", "content": "<think> tags"}],
        enable_thinking = True if thinking_alias else None,
    )
    assert [body["messages"][-1]["content"] for body in sent] == ["< think> tags"]
    if thinking_alias:
        assert sent[0]["chat_template_kwargs"] == {"enable_thinking": True}
    _, calls, finish, _ = _stream_calls(response.text)
    assert [call["function"]["name"] for call in calls] == ["Read"]
    assert finish == ["tool_calls"]


def test_resumed_external_answer_reaches_client_tools(serve, monkeypatch):
    import routes.inference as inf

    async def served_chat_template(self, model):
        return "{% if add_generation_prompt %}<think>\n{% endif %}"

    row = inf.providers_db.get_provider("c1")
    monkeypatch.setattr(
        inf.providers_db, "get_provider", lambda pid: {**row, "provider_type": "llama_cpp"}
    )
    monkeypatch.setattr(
        FakeExternalClient, "served_chat_template", served_chat_template, raising = False
    )
    response = _chat(
        serve(HERMES),
        stream = True,
        continue_final_message = True,
        messages = [*MESSAGES, {"role": "assistant", "content": "Let me check."}],
    )

    assert response.status_code == 200, response.text
    assert FakeExternalClient.calls[-1]["stream"]["continue_final_message"] is True
    _, calls, finish, _ = _stream_calls(response.text)
    assert [call["function"]["name"] for call in calls] == ["Read"]
    assert finish == ["tool_calls"]


def test_healing_can_be_switched_off(serve):
    resp = _chat(serve(HERMES), stream = True, auto_heal_tool_calls = False)

    content, calls, finish, _ = _stream_calls(resp.text)
    assert calls == [] and "<tool_call>" in content and finish == ["stop"]


def test_an_undeclared_call_stays_text(serve):
    text = HERMES.replace('"Read"', '"Delete"')
    resp = _chat(serve(text), stream = True)

    content, calls, _, _ = _stream_calls(resp.text)
    assert calls == [] and '"Delete"' in content


def test_a_hosted_provider_is_relayed_untouched(serve, monkeypatch):
    import routes.inference as inf

    row = inf.providers_db.get_provider("c1")
    monkeypatch.setattr(
        inf.providers_db,
        "get_provider",
        lambda pid: {**row, "provider_type": "openai", "base_url": "https://api.openai.com/v1"},
    )
    resp = _chat(serve(HERMES), stream = True)

    content, calls, _, _ = _stream_calls(resp.text)
    assert calls == [] and "<tool_call>" in content


DEEPSEEK = (
    "ok<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>lookup<｜tool▁sep｜>"
    '{"q": "cats"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
)
LOOKUP_TEXT = (
    'Let me look.\n<tool_call>\n{"name": "lookup", "arguments": {"q": "cats"}}\n</tool_call>'
)


@pytest.fixture()
def engine(monkeypatch):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent))
    import test_sf_client_tools_passthrough as route_test
    from core.inference.managed_engine import ManagedEngine
    from routes import managed_engine_chat

    httpx = managed_engine_chat.httpx
    backend = route_test._ScriptedBackend(route_test._fixed("plain"))
    backend.models["sf-model"].update(engine = "vllm", supports_tools = True)
    real = ManagedEngine("vllm")
    backend._managed_engine = SimpleNamespace(
        model = "sf-model",
        context = 4096,
        base_url = "http://native.test",
        headers = {"Authorization": "Bearer private"},
        engine = "vllm",
        reasoning_parser = None,
        reasoning_fields = real.reasoning_fields,
        replay_reasoning = real.replay_reasoning,
    )
    route_test._install(monkeypatch, backend)
    reply = {"text": LOOKUP_TEXT, "reasoning": {}}

    async def handle(request):
        body = json.loads(request.content)
        text = reply["text"]
        if not body.get("stream"):
            message = {"role": "assistant", "content": text, **reply["reasoning"]}
            return httpx.Response(
                200,
                json = {
                    "id": "native-id",
                    "model": "sf-model",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                },
            )
        chunks = [
            {"id": "native-id", "choices": [{"index": 0, "delta": {"content": text[i : i + 9]}}]}
            for i in range(0, len(text), 9)
        ] + [{"id": "native-id", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
        if reply["reasoning"]:
            chunks.insert(
                0, {"id": "native-id", "choices": [{"index": 0, "delta": reply["reasoning"]}]}
            )
        return httpx.Response(
            200,
            text = "".join("data: " + json.dumps(e) + "\n\n" for e in chunks) + "data: [DONE]\n\n",
        )

    client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: client(transport = httpx.MockTransport(handle), **kwargs),
    )

    def ask(
        stream,
        text = LOOKUP_TEXT,
        parser = None,
        template = None,
        reasoning_parser = None,
        parsed_reasoning = None,
        **overrides,
    ):
        import asyncio

        from routes import inference as api

        reply["text"] = text
        reply["reasoning"] = parsed_reasoning or {}
        backend.models["sf-model"]["engine_tool_parser"] = parser
        backend.models["sf-model"]["reasoning_flags"] = (
            {"supports_reasoning": True, "reasoning_style": "enable_thinking_effort"}
            if reasoning_parser
            else None
        )
        backend._managed_engine.served_template = template
        backend._managed_engine.reasoning_parser = real.reasoning_parser = reasoning_parser
        payload = route_test._request(
            tools = [route_test.LOOKUP_TOOL], stream = stream, **{"enable_tools": False, **overrides}
        )

        async def request():
            response = await api.openai_chat_completions(payload, route_test._Request(), "u")
            if not stream:
                return json.loads(response.body)["choices"][0]
            chunks = [
                json.loads(line[5:])
                async for line in response.body_iterator
                if line.startswith("data:") and line[5:].strip() != "[DONE]"
            ]
            deltas = [c["choices"][0] for c in chunks if c.get("choices")]
            return {
                "message": {
                    "content": "".join(d["delta"].get("content") or "" for d in deltas),
                    "tool_calls": [t for d in deltas for t in d["delta"].get("tool_calls") or ()],
                },
                "finish_reason": [d["finish_reason"] for d in deltas if d.get("finish_reason")][-1],
            }

        return asyncio.run(request())

    return ask


@pytest.mark.parametrize("stream", [False, True])
def test_a_managed_engine_heals_only_the_answer_after_a_prefilled_thought(engine, stream):
    thought = LOOKUP_TEXT.replace("cats", "draft")
    template = "{% if add_generation_prompt %}<think>\n{% endif %}"
    choice = engine(
        stream,
        thought + "</think>" + LOOKUP_TEXT,
        template = template,
        parallel_tool_calls = False,
    )

    assert choice["finish_reason"] == "tool_calls"
    assert "draft" in choice["message"]["content"]
    calls = choice["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in calls] == [{"q": "cats"}]

    unfinished = engine(stream, thought, template = template)
    assert unfinished["finish_reason"] == "stop"
    assert not unfinished["message"].get("tool_calls")


@pytest.mark.parametrize("stream", [False, True])
def test_managed_healing_uses_the_requested_effort(engine, stream):
    thought = LOOKUP_TEXT.replace("cats", "draft")
    choice = engine(
        stream,
        thought + "</think>" + LOOKUP_TEXT,
        template = EFFORT_TEMPLATE,
        reasoning_effort = "high",
        reasoning_parser = "qwen3",
        parallel_tool_calls = False,
    )
    [call] = choice["message"]["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"q": "cats"}
    assert "draft" in choice["message"]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_managed_healing_renders_the_actual_messages(engine, stream):
    thought = LOOKUP_TEXT.replace("cats", "draft")
    choice = engine(
        stream,
        thought + "</think>" + LOOKUP_TEXT,
        template = MESSAGE_THINK_TEMPLATE,
        messages = [{"role": "user", "content": "/think about cats"}],
        parallel_tool_calls = False,
    )
    [call] = choice["message"]["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"q": "cats"}
    assert "draft" in choice["message"]["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_managed_healing_keeps_empty_parsed_reasoning(engine, stream):
    choice = engine(
        stream,
        template = "{% if add_generation_prompt %}<think>{% endif %}",
        parsed_reasoning = {"reasoning": ""},
    )
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "lookup"
    assert choice["message"]["tool_calls"][0]["id"] != "call_0"


@pytest.mark.parametrize("stream", [False, True])
def test_managed_gemma_only_promotes_a_call_after_the_thought(engine, stream):
    call = '<|tool_call>call:lookup{q:<|"|>draft<|"|>}<tool_call|>'
    thought = f"<|channel>thought\nMaybe {call} but no.<channel|>"
    choice = engine(stream, thought + call.replace("draft", "cats"), parallel_tool_calls = False)
    assert choice["finish_reason"] == "tool_calls"
    [promoted] = choice["message"]["tool_calls"]
    assert json.loads(promoted["function"]["arguments"]) == {"q": "cats"}
    assert choice["message"]["content"] == thought


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("header", ["", "<|message_model|>"])
def test_managed_inkling_keeps_a_rehearsed_call_in_its_thought(engine, stream, header):
    draft = LOOKUP_TEXT.replace("cats", "draft")
    text = f"{header}<|content_thinking|>{draft}<|end_message|>No lookup needed."
    choice = engine(stream, text)
    assert choice["finish_reason"] == "stop"
    assert not choice["message"].get("tool_calls")
    assert choice["message"]["content"] == text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "header, closer",
    [("to=self<|message|>", "<|eom|>"), ("<|start|>assistant to=self<|message|>", "<|eot|>")],
)
def test_atem_reasoning_keeps_a_rehearsed_call_as_text(engine, stream, header, closer):
    draft = LOOKUP_TEXT.replace("cats", "draft")
    text = f"{header}{draft} but no.{closer}"
    choice = engine(stream, text)
    assert choice["finish_reason"] == "stop"
    assert not choice["message"].get("tool_calls")
    assert choice["message"]["content"] == text


@pytest.mark.parametrize("stream", [False, True])
def test_a_managed_engine_miss_is_healed_for_client_tools(engine, stream):
    choice = engine(stream)

    assert choice["finish_reason"] == "tool_calls"
    [call] = choice["message"]["tool_calls"]
    assert call["function"]["name"] == "lookup"
    assert json.loads(call["function"]["arguments"]) == {"q": "cats"}
    assert "<tool_call>" not in (choice["message"]["content"] or "")


@pytest.mark.parametrize("stream", [False, True])
def test_a_managed_engine_miss_heals_in_the_parsers_own_format(engine, stream):
    choice = engine(stream, text = DEEPSEEK, parser = "deepseek_v3")

    assert choice["finish_reason"] == "tool_calls"
    assert [c["function"]["name"] for c in choice["message"]["tool_calls"]] == ["lookup"]


def test_a_managed_kimi_stream_preserves_the_function_bearing_id(engine):
    tool_id = "functions.lookup:0"
    text = (
        f"<|tool_calls_section_begin|><|tool_call_begin|>{tool_id}<|tool_call_argument_begin|>"
        '{"q":"cats"}<|tool_call_end|><|tool_calls_section_end|>'
    )
    choice = engine(True, text = text, parser = "kimi_k2")
    [call] = choice["message"]["tool_calls"]
    assert call["id"] == tool_id
    assert call["function"]["name"] == "lookup"


def test_the_managed_studio_tool_loop_heals_in_the_parsers_own_format(engine, monkeypatch):
    from routes import managed_engine_chat

    seen = []

    async def loop(transport, **kwargs):
        seen.append(getattr(transport, "native_tool_format", None))
        yield "data: " + json.dumps(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        )

    monkeypatch.setattr(managed_engine_chat, "stream_with_studio_tools", loop)
    engine(True, text = DEEPSEEK, parser = "deepseek_v3", enable_tools = True)

    [native] = seen
    assert native is not None and native.open == "<｜tool▁calls▁begin｜>"


@pytest.mark.parametrize("stream", [False, True])
def test_a_managed_engine_heal_keeps_one_call_when_parallel_calls_are_off(engine, stream):
    second = LOOKUP_TEXT.split("\n", 1)[1].replace("cats", "dogs")
    choice = engine(stream, text = LOOKUP_TEXT + "\n" + second, parallel_tool_calls = False)

    [call] = choice["message"]["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"q": "cats"}


@pytest.mark.parametrize("stream", [False, True])
def test_managed_engine_healing_can_be_switched_off(engine, stream):
    choice = engine(stream, auto_heal_tool_calls = False)

    assert not choice["message"].get("tool_calls")
    assert "<tool_call>" in choice["message"]["content"]


def test_a_custom_server_heals_in_the_format_of_the_model_it_serves(serve, monkeypatch):
    async def served_engine(self, model):
        return None, "{{ tools }}<｜tool▁calls▁begin｜>"

    monkeypatch.setattr(FakeExternalClient, "served_engine", served_engine)
    text = DEEPSEEK.replace("lookup", "Read").replace('"q": "cats"', '"file_path": "a.txt"')

    resp = _chat(serve(text), stream = True)

    content, calls, finish, _ = _stream_calls(resp.text)
    assert [call["function"]["name"] for call in calls] == ["Read"]
    assert finish == ["tool_calls"] and "tool▁call" not in content


def test_without_a_reported_template_that_format_stays_text(serve):
    text = DEEPSEEK.replace("lookup", "Read")

    content, calls, _, _ = _stream_calls(_chat(serve(text), stream = True).text)

    assert calls == [] and "tool▁call" in content
