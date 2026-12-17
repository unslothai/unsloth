# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""OAuth for REST-backed connectors. Only the provider's fixed token endpoint sees the client secret."""

from __future__ import annotations

import asyncio
import os
import re
import time
from urllib.parse import urlencode

from core.inference import mcp_client
from core.inference.mcp_connectors import (
    DROPBOX_URL, MICROSOFT_BY_URL, SIGN_IN_WINDOW_SECONDS, SignInError, microsoft_authority,
)


def http_client():
    if mcp_client._managed_mcp_restricted():
        return mcp_client._public_http_client_factory(follow_redirects = False)
    from mcp.shared._httpx_utils import create_mcp_http_client
    return create_mcp_http_client()


def metadata(url):
    from mcp.shared.auth import OAuthMetadata

    if url in MICROSOFT_BY_URL:
        app = MICROSOFT_BY_URL[url]
        tenant = microsoft_authority(app)
        if tenant is None:
            raise SignInError(f"{app.name} requires a work or school Microsoft account.")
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
        token_endpoint_auth_methods_supported = ["client_secret_post", "none"],
    )


def _dropbox_redirect(flow, oauth):
    # Existing confidential clients already registered their callback. Public
    # clients opt in to an exact return URL, otherwise Dropbox displays a code.
    registered = os.environ.get("UNSLOTH_DROPBOX_MCP_REDIRECT_URI", "").strip()
    if registered:
        return (
            flow.redirect_uri == registered
            and oauth["oauth_client_id"] == os.environ.get("UNSLOTH_DROPBOX_MCP_CLIENT_ID", "").strip()
        )
    return bool(oauth.get("oauth_client_secret"))


async def _dropbox_code(auth, flow, oauth):
    """Dropbox's no-redirect PKCE grant for local, LAN and remote Studio."""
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
    # This flow never sets OAuth state, so it cannot be completed by the
    # public browser callback. Only the account-scoped Studio route accepts it.
    flow.dropbox_code_required = True
    await flow.authorize(auth, f"{endpoint.authorization_endpoint}?{urlencode(params)}")
    result = await flow.wait_for_callback()
    async with http_client() as client:
        return await client.post(str(endpoint.token_endpoint), data = {
            "grant_type": "authorization_code",
            "client_id": oauth["oauth_client_id"],
            "code": result.code,
            "code_verifier": pkce.code_verifier,
        }, follow_redirects = False)


async def _microsoft_device(auth, flow, oauth):
    """Entra public clients have no secret or return address. Only the short user code leaves Studio."""
    endpoint = auth.context.oauth_metadata
    client_id = oauth["oauth_client_id"]
    async with http_client() as client:
        response = await client.post(
            str(endpoint.issuer).rstrip("/") + "/oauth2/v2.0/devicecode",
            data = {"client_id": client_id, "scope": " ".join(oauth["oauth_scopes"])},
            follow_redirects = False,
        )
        if response.status_code != 200:
            raise SignInError("Microsoft declined device sign-in. Check the application ID, tenant and public client settings.")
        grant = response.json()
        interval = max(1, int(grant.get("interval", 5)))
        deadline = time.monotonic() + min(int(grant["expires_in"]), SIGN_IN_WINDOW_SECONDS)
        flow.microsoft_user_code = grant["user_code"]
        flow.authorization_url = "https://microsoft.com/devicelogin"
        flow.status = "waiting"
        flow.url_ready.set()
        try:
            while time.monotonic() + interval < deadline:
                await asyncio.sleep(interval)
                response = await client.post(str(endpoint.token_endpoint), data = {
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                    "client_id": client_id,
                    "device_code": grant["device_code"],
                }, follow_redirects = False)
                if response.status_code == 200:
                    return response
                if response.status_code == 429:
                    interval += 5
                    continue
                if response.status_code != 400:
                    raise SignInError("Could not check the Microsoft sign-in. Try again.")
                error = response.json().get("error")
                if error == "authorization_pending":
                    continue
                if error == "slow_down":
                    interval += 5
                    continue
                if error in ("authorization_declined", "access_denied"):
                    raise SignInError("Microsoft sign-in was declined.")
                if error == "expired_token":
                    break
                raise SignInError("Microsoft declined device sign-in. Enable public client flows or use a web client.")
            raise SignInError("The Microsoft code expired. Sign in again for a new code.")
        finally:
            flow.microsoft_user_code = None
            if flow.status == "waiting":
                flow.status = "finishing"


async def sign_in(url, flow, oauth):
    if not oauth.get("oauth_client_id"):
        raise SignInError("Configure the app credentials before signing in.")
    auth = mcp_client._oauth(url, oauth_web = flow, **oauth)
    auth.httpx_client_factory = http_client
    await auth._initialize()
    auth.context.oauth_metadata = metadata(url)
    if url in MICROSOFT_BY_URL and not oauth.get("oauth_client_secret"):
        response = await _microsoft_device(auth, flow, oauth)
    elif url == DROPBOX_URL and not _dropbox_redirect(flow, oauth):
        response = await _dropbox_code(auth, flow, oauth)
        if response.status_code in (400, 401):
            raise SignInError("Dropbox declined the code. Sign in again and paste the new code.")
    else:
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
