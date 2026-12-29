# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import providers
from models.inference import ChatCompletionRequest
from routes import inference as inference_route
from utils.account_context import OWNER, arun_as, as_api_caller, run_as

INFERENCE_KEY = as_api_caller(replace(OWNER, load_policy = "never"))
FULL_KEY = as_api_caller(OWNER)


@pytest.fixture(autouse = True)
def _defaults(monkeypatch):
    monkeypatch.delenv(providers._BLOCK_PRIVATE_ENV, raising = False)
    monkeypatch.setattr(providers, "_managed_private_urls_allowed", lambda: False)


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8080/v1", "http://192.168.1.50:8000/v1", "http://[::1]:9/v1"]
)
def test_an_inference_key_cannot_choose_a_private_url(url):
    with pytest.raises(ValueError, match = "inference-only API key"):
        run_as(INFERENCE_KEY, providers.refuse_private_url_for_inference_key, url)


@pytest.mark.parametrize("account", [OWNER, FULL_KEY])
def test_the_owner_and_a_full_key_keep_private_urls(account):
    run_as(account, providers.refuse_private_url_for_inference_key, "http://127.0.0.1:8080/v1")


def test_an_inference_key_keeps_public_and_shipped_urls():
    run_as(
        INFERENCE_KEY,
        providers.refuse_private_url_for_inference_key,
        "https://[2606:4700:4700::1111]/v1",
    )
    run_as(
        INFERENCE_KEY,
        providers.refuse_private_url_for_inference_key,
        providers.get_base_url("openai"),
    )


def test_the_owner_opt_in_for_private_urls_applies(monkeypatch):
    monkeypatch.setattr(providers, "_managed_private_urls_allowed", lambda: True)
    run_as(
        INFERENCE_KEY, providers.refuse_private_url_for_inference_key, "http://127.0.0.1:8080/v1"
    )


def _request():
    async def disconnected():
        return False

    return SimpleNamespace(
        headers = {},
        state = SimpleNamespace(skip_api_monitor = False),
        url = SimpleNamespace(path = "/v1/chat/completions"),
        method = "POST",
        is_disconnected = disconnected,
    )


def test_the_chat_proxy_refuses_a_request_chosen_private_url_for_an_inference_key():
    payload = ChatCompletionRequest(
        messages = [{"role": "user", "content": "hi"}],
        provider_type = "custom",
        provider_base_url = "http://127.0.0.1:1/v1",
        external_model = "m",
    )
    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            arun_as(INFERENCE_KEY, inference_route._proxy_to_external_provider(payload, _request()))
        )
    assert caught.value.status_code == 400
    assert "inference-only API key" in str(caught.value.detail)


def test_only_a_request_chosen_private_check_asks_for_a_pin():
    public = "https://8.8.8.8/v1"
    assert run_as(INFERENCE_KEY, providers.refuse_private_url_for_inference_key, public) is True
    assert not run_as(
        INFERENCE_KEY,
        providers.refuse_private_url_for_inference_key,
        providers.get_base_url("openai"),
    )
    assert not run_as(FULL_KEY, providers.refuse_private_url_for_inference_key, public)


def test_a_pinned_inference_key_request_cannot_rebind_to_loopback(monkeypatch):
    import socket

    import httpx
    from core.inference import external_provider

    def rebound(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    async def scenario():
        assert external_provider._client() is external_provider._http_client
        providers.pin_public_egress()
        client = external_provider._client()
        assert client is not external_provider._http_client
        monkeypatch.setattr(socket, "getaddrinfo", rebound)
        with pytest.raises(httpx.ConnectError):
            await client.get("http://rebind.example.test:9/v1/models")

    asyncio.run(arun_as(INFERENCE_KEY, scenario()))
    assert not providers.public_only_egress()
