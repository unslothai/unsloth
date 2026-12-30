# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dropbox OAuth. Only the provider's fixed token endpoint sees the client secret."""

from __future__ import annotations

import asyncio
import os
import time
from urllib.parse import urlencode

from core.inference import mcp_client
from core.inference.mcp_connectors import DROPBOX_URL, SignInError


def http_client():
    if mcp_client._managed_mcp_restricted():
        return mcp_client._public_http_client_factory(follow_redirects = False)
    from mcp.shared._httpx_utils import create_mcp_http_client
    return create_mcp_http_client()


def metadata(url):
    from mcp.shared.auth import OAuthMetadata
    if url != DROPBOX_URL:
        raise ValueError("Unknown OAuth provider")
    return OAuthMetadata(
        issuer = "https://www.dropbox.com",
        authorization_endpoint = "https://www.dropbox.com/oauth2/authorize",
        token_endpoint = "https://api.dropboxapi.com/oauth2/token",
        token_endpoint_auth_methods_supported = ["client_secret_post", "none"],
    )


def _dropbox_redirect(flow, oauth):
    # Without a registered return URL, Dropbox shows the user a code instead.
    registered = os.environ.get("UNSLOTH_DROPBOX_MCP_REDIRECT_URI", "").strip()
    if registered:
        return (
            flow.redirect_uri == registered
            and oauth["oauth_client_id"]
            == os.environ.get("UNSLOTH_DROPBOX_MCP_CLIENT_ID", "").strip()
        )
    return bool(oauth.get("oauth_client_secret"))


async def _dropbox_code(auth, flow, oauth):
    from mcp.client.auth.oauth2 import PKCEParameters

    pkce = PKCEParameters.generate()
    endpoint = auth.context.oauth_metadata
    params = {
        "client_id": oauth["oauth_client_id"],
        "response_type": "code",
        "scope": " ".join(oauth["oauth_scopes"]),
        "token_access_type": "offline",
        "code_challenge": pkce.code_challenge,
        "code_challenge_method": "S256",
    }
    if flow.fresh:
        params["force_reapprove"] = "true"
    # No OAuth state: only the account-scoped Studio route, not the public callback, can finish this.
    flow.dropbox_code_required = True
    await flow.authorize(auth, f"{endpoint.authorization_endpoint}?{urlencode(params)}")
    result = await flow.wait_for_callback()
    async with http_client() as client:
        return await client.post(
            str(endpoint.token_endpoint),
            data = {
                "grant_type": "authorization_code",
                "client_id": oauth["oauth_client_id"],
                "code": result.code,
                "code_verifier": pkce.code_verifier,
            },
            follow_redirects = False,
        )


async def sign_in(url, flow, oauth):
    if not oauth.get("oauth_client_id"):
        raise SignInError("Configure the app credentials before signing in.")
    auth = mcp_client._oauth(url, oauth_web = flow, **oauth)
    auth.httpx_client_factory = http_client
    await auth._initialize()
    auth.context.oauth_metadata = metadata(url)
    if not _dropbox_redirect(flow, oauth):
        response = await _dropbox_code(auth, flow, oauth)
        if response.status_code in (400, 401):
            raise SignInError("Dropbox declined the code. Sign in again and paste the new code.")
    else:

        async def authorize(link):
            extra = "&force_reapprove=true" if flow.fresh else ""
            await flow.authorize(auth, link + "&token_access_type=offline" + extra)

        auth.context.redirect_handler = authorize
        request = await auth._perform_authorization()
        async with http_client() as client:
            response = await client.send(request, follow_redirects = False)
    if response.status_code != 200:
        raise SignInError(
            "Sign-in failed. Check the app credentials, redirect URL and permissions."
        )
    await auth._handle_token_response(response)
    if not has_access(auth.context.current_tokens, oauth):
        raise SignInError(
            "The app did not grant the requested read permissions. Check consent and reconnect."
        )


def has_access(tokens, oauth):
    if not tokens or not tokens.access_token:
        return False
    return set(oauth["oauth_scopes"]).issubset((tokens.scope or "").split())


async def bearer(
    url,
    oauth,
    refused = None,
    *,
    final_refusal = False,
):
    """Serialize refresh with other Studio clients and preserve rotating refresh tokens."""
    if (
        not oauth.get("oauth_session")
        or not oauth.get("oauth_scopes")
        or oauth.get("oauth_isolated")
    ):
        raise mcp_client.McpSignInRequired()
    auth = mcp_client._oauth(url, **oauth)
    lock = mcp_client.oauth_refresh_lock(auth.mcp_url)
    while not lock.acquire(blocking = False):
        await asyncio.sleep(0.05)
    try:
        await auth._initialize()
        auth.context.oauth_metadata = metadata(url)
        tokens = auth.context.current_tokens
        if final_refusal:
            # Another request may have rotated the token while this retry was in flight.
            if tokens and tokens.access_token == refused:
                await auth.token_storage_adapter.clear()
                mcp_client._invalidate_oauth_catalog(
                    oauth.get("oauth_server_id"), oauth["oauth_session"]
                )
            return
        if has_access(tokens, oauth):
            expiry = await auth.token_storage_adapter.get_token_expiry()
            if refused != tokens.access_token and (expiry is None or expiry > time.time() + 30):
                return tokens.access_token
            if tokens.refresh_token:
                request = await auth._refresh_token()
                async with http_client() as client:
                    response = await client.send(request, follow_redirects = False)
                if response.status_code == 429 or response.status_code >= 500:
                    raise RuntimeError(
                        "The provider could not refresh the sign-in. Try again shortly."
                    )
                if await auth._handle_refresh_response(response):
                    tokens = auth.context.current_tokens
                    if has_access(tokens, oauth):
                        return tokens.access_token
        await auth.token_storage_adapter.clear()
        mcp_client._invalidate_oauth_catalog(oauth.get("oauth_server_id"), oauth["oauth_session"])
        raise mcp_client.McpSignInRequired()
    finally:
        lock.release()
