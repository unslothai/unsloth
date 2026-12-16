# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""OAuth for REST-backed connectors. Only the provider's fixed token endpoint sees the client secret."""

from __future__ import annotations

import asyncio
import os
import re
import time

from core.inference import mcp_client
from core.inference.mcp_connectors import DROPBOX_URL, MICROSOFT_BY_URL, SignInError


def http_client():
    if mcp_client._managed_mcp_restricted():
        return mcp_client._public_http_client_factory(follow_redirects = False)
    from mcp.shared._httpx_utils import create_mcp_http_client
    return create_mcp_http_client()


def metadata(url):
    from mcp.shared.auth import OAuthMetadata

    if url in MICROSOFT_BY_URL:
        tenant = os.environ.get("UNSLOTH_MICROSOFT_TENANT_ID") or "common"
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]{0,252}", tenant):
            raise SignInError("Check the Microsoft tenant ID in Studio's environment.")
        issuer = f"https://login.microsoftonline.com/{tenant}"
        authorize = issuer + "/oauth2/v2.0/authorize"
        token = issuer + "/oauth2/v2.0/token"
    elif url == DROPBOX_URL:
        issuer = "https://www.dropbox.com"
        authorize = issuer + "/oauth2/authorize"
        token = "https://api.dropboxapi.com/oauth2/token"
    else:
        raise ValueError("Unknown OAuth provider")
    return OAuthMetadata(
        issuer = issuer,
        authorization_endpoint = authorize,
        token_endpoint = token,
        token_endpoint_auth_methods_supported = ["client_secret_post"],
    )


async def sign_in(url, flow, oauth):
    if not oauth.get("oauth_client_id") or not oauth.get("oauth_client_secret"):
        raise SignInError("Configure the app credentials before signing in.")
    auth = mcp_client._oauth(url, oauth_web = flow, **oauth)
    auth.httpx_client_factory = http_client
    await auth._initialize()
    auth.context.oauth_metadata = metadata(url)
    if url == DROPBOX_URL:
        async def authorize(link):
            extra = "&force_reapprove=true" if flow.fresh else ""
            await flow.authorize(auth, link + "&token_access_type=offline" + extra)
        auth.context.redirect_handler = authorize
    request = await auth._perform_authorization()
    async with http_client() as client:
        response = await client.send(request, follow_redirects = False)
    if response.status_code != 200:
        raise SignInError("Sign-in failed. Check the app credentials, redirect URL and permissions.")
    await auth._handle_token_response(response)
    if not has_access(auth.context.current_tokens, oauth):
        raise SignInError("The app did not grant the requested read permissions. Check consent and reconnect.")


def has_access(tokens, oauth):
    if not tokens or not tokens.access_token:
        return False
    granted = {s.removeprefix("https://graph.microsoft.com/").lower() for s in (tokens.scope or "").split()}
    required = {s.lower() for s in oauth["oauth_scopes"]} - {"offline_access"}
    return required.issubset(granted)


async def bearer(url, oauth, refused = None):
    """Serialize refresh with other Studio clients and preserve rotating refresh tokens."""
    if not oauth.get("oauth_session") or not oauth.get("oauth_scopes") or oauth.get("oauth_isolated"):
        raise mcp_client.McpSignInRequired()
    auth = mcp_client._oauth(url, **oauth)
    lock = mcp_client.oauth_refresh_lock(auth.mcp_url)
    while not lock.acquire(blocking = False):
        await asyncio.sleep(0.05)
    try:
        await auth._initialize()
        auth.context.oauth_metadata = metadata(url)
        tokens = auth.context.current_tokens
        if has_access(tokens, oauth):
            expiry = await auth.token_storage_adapter.get_token_expiry()
            if refused != tokens.access_token and (expiry is None or expiry > time.time() + 30):
                return tokens.access_token
            if tokens.refresh_token:
                request = await auth._refresh_token()
                async with http_client() as client:
                    response = await client.send(request, follow_redirects = False)
                if response.status_code == 429 or response.status_code >= 500:
                    raise RuntimeError("The provider could not refresh the sign-in. Try again shortly.")
                if await auth._handle_refresh_response(response):
                    tokens = auth.context.current_tokens
                    if has_access(tokens, oauth):
                        return tokens.access_token
        await auth.token_storage_adapter.clear()
        mcp_client._invalidate_oauth_catalog(oauth.get("oauth_server_id"), oauth["oauth_session"])
        raise mcp_client.McpSignInRequired()
    finally:
        lock.release()
