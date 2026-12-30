# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import usage_cap
from core.inference.orchestrator import InferenceOrchestrator
from core.rag import embeddings as rag
from core.rag.embeddings import encode, encode_with_identity
from routes import inference
from . import test_chat_generation_runs_connections as durable
from . import test_kimi_k3_provider as kimi
from . import test_openai_embeddings_studio_fallback as embeddings
from . import test_systemone_connections as decisions
from .test_chat_generation_runs_connections import thread
from .test_openai_embeddings_studio_fallback import studio_embedder
from .test_systemone_connections import studio, upstream
from .test_usage_cap import (
    allow_extra_reply,
    fresh,
    limit,
    replying,
    settled,
    spend_the_limit,
    used,
)


@pytest.mark.usefixtures("fresh", "studio")
@pytest.mark.parametrize("kind", ["local", "cloud", "unreported"])
def test_decisions_charge_the_report_or_estimate_the_questions(kind, upstream, monkeypatch):
    reply = decisions.UPSTREAM.copy()
    if kind == "unreported":
        del reply["usage"]
        upstream.replies[0] = httpx.Response(200, json = reply)
    with decisions._client() as client:
        if kind == "local":

            def decide(*args):
                upstream.calls.append(args)
                return {**decisions.UPSTREAM, "truncated": False}

            monkeypatch.setattr(decisions.laya_runtime, "decide", decide)
        else:
            saved = client.put("/api/settings/systemone", json = {"model": decisions._connection()})
            assert saved.status_code == 200, saved.text
        limit(separate = True, local_cap = 50, cloud_cap = 50)
        assert decisions._post(client, "default").json() == reply
        assert used("cloud") >= 50 if kind == "unreported" else used(kind) == 50
        refused = decisions._post(client, "default")
        assert refused.status_code == 429 and int(refused.headers["retry-after"]) > 0
        assert refused.json()["detail"]["error_type"] == "api_usage_error"
        assert len(upstream.calls) == 1


@pytest.mark.usefixtures("fresh")
def test_media_ingestion_stops_between_embedding_batches(monkeypatch):
    from core.rag import ingestion
    from .test_rag_media_sources import _fake_backend

    backend, posted, _ = _fake_backend(monkeypatch, mmproj = "p.gguf")
    monkeypatch.setattr(backend, "_watch_projector", lambda: None)
    monkeypatch.setattr(rag, "_get_backend", lambda _: backend)
    monkeypatch.setattr(rag, "_backend_choice", lambda *a: "llama-server")
    monkeypatch.setattr(rag.config, "EMBED_MEDIA_BATCH", 2)
    try:
        limit(separate = True, local_cap = 1500)
        with pytest.raises(usage_cap.TokenLimitReached):
            ingestion.embed_media([b"a", b"b", b"c"], "vision")
        assert len(posted) == 1 and len(posted[0][1]["content"]) == 2
        assert used("local") == 2000
    finally:
        backend._shutdown()


@pytest.mark.usefixtures("fresh")
@pytest.mark.parametrize("kind", ["studio", "gguf", "connection"])
def test_embeddings_charge_the_serving_model_once(studio_embedder, kind):
    resident = kind == "gguf"
    studio_embedder.setattr(rag, "encode_with_identity", encode_with_identity)
    studio_embedder.setattr(rag, "embedding_identity", lambda _: embeddings.IDENTITY)
    if kind == "connection":
        from core.rag import embed_connection
        from .test_rag_embed_connection import _server, _vectors

        def provider(request, n):
            response = _vectors(request, n).json()
            return httpx.Response(200, json = {**response, "usage": {"prompt_tokens": 17}})

        calls, http = _server(provider)
        studio_embedder.setattr(embed_connection, "_remote_http_client", lambda: http)
        backend = embed_connection.ConnectionEmbeddingBackend()
        studio_embedder.setattr(rag, "encode", encode)
        studio_embedder.setattr(rag, "_get_backend", lambda _: backend)

        studio_embedder.setattr(
            embeddings.rag_config, "effective_embedding_model", lambda: "connection:provider/model"
        )
        studio_embedder.setattr(
            embed_connection,
            "resolve_connection_model",
            lambda _: (
                {"id": "provider", "provider_type": "custom", "base_url": "https://example.org"},
                "model",
            ),
        )
        studio_embedder.setattr(inference, "_request_may_use_saved_provider_key", lambda _: True)

    class Client:
        async def post(self, *_args, **_kwargs):
            return httpx.Response(200, json = {"data": [], "usage": {"prompt_tokens": 9}})

        async def aclose(self):
            pass

    studio_embedder.setattr(inference, "_cancelable_nonstreaming_client", Client)
    studio_embedder.setattr(
        inference,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(
            is_loaded = resident,
            is_embedding_gguf = resident,
            base_url = "http://llama.test",
            context_length = 512,
            model_identifier = "org/E-GGUF",
        ),
    )
    source = "cloud" if kind == "connection" else "local"
    limit(separate = True, local_cap = 9, cloud_cap = 34)
    body = {"input": ["alpha", "beta"]}
    assert embeddings._http_error({**body, "dimensions": 4}).status_code == 400
    assert used(source) == 0
    assert embeddings._call(body)["usage"]["prompt_tokens"] == 9
    if kind == "connection":
        from core.rag import retrieval, ingestion

        assert used(source) == 17
        name = embeddings.rag_config.effective_embedding_model()
        retrieval._query_vector("third", name)
        assert used(source) == 34
        with pytest.raises(usage_cap.TokenLimitReached):
            ingestion._embed_pass(["fourth"], name)
        assert len(calls) == 2
    else:
        assert used(source) == 9
        if kind == "studio":
            with pytest.raises(usage_cap.TokenLimitReached):
                encode_with_identity(["document"], model_name = embeddings.MODEL)
    assert embeddings._http_error(body).status_code == 429


@pytest.mark.usefixtures("fresh")
@pytest.mark.parametrize("first", [kimi._SEARCH_CALL, kimi._PLAIN], ids = ["search", "fallback"])
def test_kimi_search_observes_the_limit_before_the_followup(monkeypatch, first):
    first = first.replace(
        b"data: [DONE]",
        b'data: {"usage":{"prompt_tokens":90,"completion_tokens":10}}\n\ndata: [DONE]',
    )
    requests = kimi._capture(monkeypatch, [first, kimi._PLAIN])
    limit(100)
    with pytest.raises(usage_cap.TokenLimitReached):
        kimi._stream("kimi-k3", enabled_tools = ["web_search"])
    assert len(requests) == 1 and used() == 100


@pytest.mark.usefixtures("fresh")
def test_legacy_generation_is_metered_by_the_worker(monkeypatch):
    worker = InferenceOrchestrator.__new__(InferenceOrchestrator)
    worker.active_model_name = "model"
    worker._stop_ledger = SimpleNamespace(read_by_worker = lambda: True)
    monkeypatch.setattr(worker, "_ensure_subprocess_alive", lambda: True)

    def generate(stats_holder, **_):
        yield "answer"
        if stats_holder is not None:
            stats_holder["stats"] = {"usage": {"prompt_tokens": 6, "completion_tokens": 4}}

    monkeypatch.setattr(worker, "_generate_dispatched", generate)
    monkeypatch.setattr(inference, "get_inference_backend", lambda: worker)
    app = FastAPI()
    app.add_api_route("/generate/stream", inference.generate_stream, methods = ["POST"])
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    body = {"messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as client:
        before = client.post("/generate/stream", json = body)
        assert '"content": "answer"' in before.text
        limit(10)
        assert client.post("/generate/stream", json = body).content == before.content
        assert used() == 10
        assert client.post("/generate/stream", json = body).status_code == 429


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh", "thread")
async def test_a_detached_durable_reply_spends_one_override_even_on_replay():
    with durable._Server(chunks = 3) as upstream, replying(in_chat = False):
        durable._connection(f"http://127.0.0.1:{upstream.server_address[1]}/v1")
        supervisor = durable.ChatGenerationSupervisor(SimpleNamespace(state = SimpleNamespace()))
        spend_the_limit()
        allow_extra_reply()
        await durable._create(supervisor)
        await asyncio.wait_for(supervisor._tasks["run-1"], 30)
        assert durable._chunk_text() == "w0 w1 w2 "
        assert settled().extra == "used"
        charged = used()
        assert charged > 110
        assert not (await durable._create(supervisor))["created"]
        assert used() == charged and len(upstream.requests) == 1
