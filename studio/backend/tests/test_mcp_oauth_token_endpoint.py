# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A later connection must refresh at the server's advertised token endpoint, not at <origin>/token."""

import asyncio
import time

import pytest
from mcp.client.auth import oauth2
from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

from core.inference import mcp_client

URL = "https://mcp.example.com/mcp"
TOKEN_ENDPOINT = "https://mcp.example.com/api/auth/oauth2/token"
http = getattr(oauth2, "httpx2", None) or oauth2.httpx


def _metadata():
    return OAuthMetadata(
        issuer = "https://mcp.example.com/api/auth",
        authorization_endpoint = "https://mcp.example.com/api/auth/oauth2/authorize",
        token_endpoint = TOKEN_ENDPOINT,
    )


async def _sign_in():
    auth = mcp_client._oauth(URL)
    await auth.token_storage_adapter.set_client_info(
        OAuthClientInformationFull(
            client_id = "client",
            redirect_uris = ["http://localhost:1/callback"],
            token_endpoint_auth_method = "none",
        )
    )
    auth.context.oauth_metadata = _metadata()
    await auth.token_storage_adapter.set_tokens(
        OAuthToken(access_token = "old", refresh_token = "r0", expires_in = 1)
    )


async def _first_request_of_next_connection():
    gen = mcp_client._oauth(URL).async_auth_flow(http.Request("POST", URL))
    try:
        return await gen.asend(None)
    finally:
        await gen.aclose()


def _studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_client, "_oauth_token_store", None)


def test_refresh_uses_the_discovered_token_endpoint(tmp_path, monkeypatch):
    _studio(tmp_path, monkeypatch)
    asyncio.run(_sign_in())
    time.sleep(1.1)

    request = asyncio.run(_first_request_of_next_connection())

    assert str(request.url) == TOKEN_ENDPOINT
    assert b"grant_type=refresh_token" in request.content


def _no_discovery(auth, monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("a stored sign-in must refresh without asking the MCP server again")

    monkeypatch.setattr(auth, "httpx_client_factory", refuse)


@pytest.mark.parametrize("expires_in", [1, 3600])
@pytest.mark.parametrize("auth_server", [None, "https://login.example.com"])
def test_a_stored_sign_in_can_refresh_after_a_restart(
    tmp_path, monkeypatch, auth_server, expires_in
):
    _studio(tmp_path, monkeypatch)
    endpoint = "https://login.example.com/oauth/token"

    async def sign_in():
        auth = mcp_client._oauth(URL)
        await auth._initialize()
        auth.context.client_info = OAuthClientInformationFull(
            client_id = "client",
            redirect_uris = ["http://localhost:1/callback"],
            token_endpoint_auth_method = "none",
        )
        await auth.token_storage_adapter.set_client_info(auth.context.client_info)
        auth.context.auth_server_url = auth_server
        auth.context.oauth_metadata = OAuthMetadata(
            issuer = "https://login.example.com",
            authorization_endpoint = "https://login.example.com/authorize",
            token_endpoint = endpoint,
        )
        body = {
            "access_token": "old",
            "refresh_token": "r0",
            "token_type": "Bearer",
            "expires_in": expires_in,
        }
        await auth._handle_token_response(
            http.Response(200, json = body, request = http.Request("POST", endpoint))
        )

    async def after_restart():
        auth = mcp_client._oauth(URL)
        _no_discovery(auth, monkeypatch)
        gen = auth.async_auth_flow(http.Request("POST", URL))
        try:
            sent = await gen.asend(None)
            if expires_in > 1:
                assert sent.headers["Authorization"] == "Bearer old"
                sent = await gen.asend(http.Response(401, request = sent))
            return sent
        finally:
            await gen.aclose()

    asyncio.run(sign_in())
    if expires_in == 1:
        time.sleep(1.1)
    sent = asyncio.run(after_restart())
    assert str(sent.url) == endpoint
    assert b"refresh_token=r0" in sent.content


def test_clearing_tokens_forgets_the_endpoint(tmp_path, monkeypatch):
    _studio(tmp_path, monkeypatch)
    asyncio.run(_sign_in())
    asyncio.run(mcp_client.clear_oauth_tokens_async(URL))

    async def loaded():
        auth = mcp_client._oauth(URL)
        await auth._initialize()
        return auth.context.oauth_metadata

    assert asyncio.run(loaded()) is None


@pytest.mark.parametrize("moved", [False, True])
def test_a_token_is_only_renewed_where_it_came_from(tmp_path, monkeypatch, moved):
    """fastmcp>=4.2.12 saves the token endpoint with the token; the saved metadata may name another server."""
    _studio(tmp_path, monkeypatch)

    async def next_connection():
        auth = mcp_client._oauth(URL)
        if not hasattr(auth.context, "token_client_id"):
            pytest.skip("this fastmcp does not save where a token came from")
        store = mcp_client._oauth_store()
        raw = await store.get(key = auth.mcp_url, collection = mcp_client._OAUTH_METADATA_COLLECTION)
        if moved:
            raw["token_endpoint"] = "https://elsewhere.example.com/token"
            await store.put(
                key = auth.mcp_url, value = raw, collection = mcp_client._OAUTH_METADATA_COLLECTION
            )
        adapter = auth.token_storage_adapter
        key = adapter._get_token_cache_key()
        token = await adapter._storage_oauth_token.get(key = key)
        await adapter._storage_oauth_token.put(
            key = key, value = token.model_copy(update = {"token_endpoint": TOKEN_ENDPOINT})
        )
        await auth._initialize()
        return auth.context

    asyncio.run(_sign_in())
    context = asyncio.run(next_connection())
    assert context.can_refresh_token() is not moved
    assert (context.oauth_metadata is None) is moved
