# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""An inference only key chats without the account's saved memory; the UI and a full key keep it."""

import json

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import routes.inference as inference_route
from auth import authentication, storage
from core import chat_memory
from storage import studio_db

from .llama_backend_double import FakeLlamaCppBackend
from .mcp_harness import isolated_auth, owner_auth  # noqa: F401  (fixtures)

SECRET = "The passphrase is violet-otter"
USER = [{"role": "user", "content": "hi"}]


class _Backend(FakeLlamaCppBackend):
    context_length = 65536
    _effective_context_length = 65536

    def _request_reasoning_kwargs(self, *_args, **_kwargs):
        return {}

    def count_chat_tokens(
        self,
        messages,
        *_args,
        on_prompt = None,
        **_kwargs,
    ):
        text = json.dumps(messages)
        if on_prompt is not None:
            on_prompt(text)
        return len(text)


@pytest.fixture
def client(owner_auth, monkeypatch):  # noqa: F811
    studio_db.upsert_chat_thread(
        {"id": "chat", "title": "t", "modelType": "base", "createdAt": 1, "archived": False}
    )
    studio_db.upsert_app_settings({"learned_memory_enabled": True})
    revision = chat_memory.read()["revision"]
    chat_memory.update(None, "passphrase", SECRET, revision)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", _Backend)

    async def proxy(payload, *_args, **_kwargs):
        return JSONResponse([m.model_dump(exclude_none = True) for m in payload.messages])

    monkeypatch.setattr(inference_route, "_proxy_to_external_provider", proxy)
    app = FastAPI()
    app.include_router(inference_route.router, prefix = "/v1")
    return TestClient(app)


def _headers(caller):
    if caller == "ui":
        return {"Authorization": f"Bearer {authentication.create_access_token('unsloth')}"}
    raw, _row = storage.create_api_key(username = "unsloth", name = "k", access = caller)
    return {"Authorization": f"Bearer {raw}"}


def _post(client, caller, path, **body):
    response = client.post(path, json = {"messages": USER, **body}, headers = _headers(caller))
    assert response.status_code == 200, response.text
    return response.text


CHAT = {
    "thread_id": "chat",
    "provider_type": "openai",
    "external_model": "m",
    "context_window": 65536,
}


@pytest.mark.parametrize("caller, sent", [("ui", True), ("full", True), ("inference", False)])
def test_memory_reaches_a_provider_only_for_the_owner(client, caller, sent):
    assert (SECRET in _post(client, caller, "/v1/chat/completions", **CHAT)) is sent


@pytest.mark.parametrize("caller, sent", [("ui", True), ("full", True), ("inference", False)])
def test_a_count_prices_memory_only_for_the_owner(client, caller, sent):
    body = _post(client, caller, "/v1/chat/count_tokens", thread_id = "chat", breakdown = True)
    assert (SECRET in body) is sent
    assert ("memory_tokens" in body) is sent


@pytest.mark.parametrize("caller", ["ui", "full", "inference"])
def test_a_request_body_cannot_set_the_scheduler_memory_field(client, caller):
    studio_db.upsert_app_settings({"learned_memory_enabled": False})
    fields = {"_scheduled_memory": {"projectId": None}, "_scheduled_memory_limit": 65536}
    counted = _post(client, caller, "/v1/chat/count_tokens", breakdown = True, **fields)
    chat = {key: value for key, value in CHAT.items() if key != "thread_id"}
    assert SECRET not in counted + _post(client, caller, "/v1/chat/completions", **chat, **fields)


@pytest.mark.parametrize("scope, sent", [("inference", False), ("full", True)])
def test_keyless_access_reads_memory_only_with_full_scope(client, monkeypatch, scope, sent):
    from utils import keyless_api_access
    from utils.account_context import OWNER, as_api_caller, run_as

    monkeypatch.setattr(keyless_api_access, "get_keyless_api_access_scope", lambda: scope)
    text = run_as(as_api_caller(OWNER), chat_memory.context, "chat", 65536)["text"]
    assert (SECRET in text) is sent
    assert bool(run_as(as_api_caller(OWNER), chat_memory.offer, "chat")) is sent
