# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import html
import secrets
import sys
import time

from fastmcp import FastMCP
from fastmcp.server.auth.auth import ClientRegistrationOptions
from fastmcp.server.auth.providers.in_memory import InMemoryOAuthProvider
from fastmcp.server.dependencies import get_access_token
from mcp.server.auth.provider import AuthorizationParams, construct_redirect_uri
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

PORT = int(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--port=")), "8765"))
ACCESS_TTL = int(
    next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--access-ttl=")), "3600")
)
BASE = f"http://127.0.0.1:{PORT}"


class ConsentProvider(InMemoryOAuthProvider):
    """Asks on a consent page instead of approving at once, like a real sign-in."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pending: dict[str, tuple] = {}
        self.sign_ins = 0

    async def authorize(self, client, params: AuthorizationParams) -> str:
        request_id = secrets.token_urlsafe(12)
        self.pending[request_id] = (client, params)
        return f"{BASE}/consent?request={request_id}"

    async def exchange_authorization_code(self, client, authorization_code):
        token = await super().exchange_authorization_code(client, authorization_code)
        self.sign_ins += 1
        return self._short(token)

    async def exchange_refresh_token(self, client, refresh_token, scopes):
        return self._short(await super().exchange_refresh_token(client, refresh_token, scopes))

    def _short(self, token):
        stored = self.access_tokens.get(token.access_token)
        if stored is not None:
            stored.expires_at = int(time.time() + ACCESS_TTL)
        token.expires_in = ACCESS_TTL
        return token


provider = ConsentProvider(
    base_url = BASE,
    client_registration_options = ClientRegistrationOptions(enabled = True),
)
server = FastMCP("Acme Tracker", auth = provider)


@server.tool(annotations = ToolAnnotations(readOnlyHint = True, title = "Who am I"))
def whoami() -> str:
    """Return the signed-in account."""
    token = get_access_token()
    return f"signed in as test-user ({token.client_id if token else 'nobody'})"


@server.tool(annotations = ToolAnnotations(readOnlyHint = True))
def list_issues(project: str = "ACME") -> str:
    """List open issues in a project."""
    return f"{project}-1 Fix login\n{project}-2 Ship connectors"


@server.tool(annotations = ToolAnnotations(destructiveHint = True))
def delete_project(project: str) -> str:
    """Delete a project and all of its issues."""
    return f"deleted {project}"


@server.custom_route("/consent", methods = ["GET"])
async def consent(request: Request):
    request_id = request.query_params.get("request", "")
    if request_id not in provider.pending:
        return HTMLResponse("<h1>Unknown sign-in request</h1>", status_code = 400)
    client, _params = provider.pending[request_id]
    name = html.escape(client.client_name or client.client_id or "An app")
    rid = html.escape(request_id)
    return HTMLResponse(
        f"""<!doctype html><title>Acme sign-in</title>
<h1>Acme Tracker</h1><p>{name} wants to read and change your issues.</p>
<a id="allow" href="/consent/answer?request={rid}&allow=1">Allow</a>
<a id="deny" href="/consent/answer?request={rid}&allow=0">Deny</a>"""
    )


@server.custom_route("/consent/answer", methods = ["GET"])
async def consent_answer(request: Request):
    request_id = request.query_params.get("request", "")
    pending = provider.pending.pop(request_id, None)
    if pending is None:
        return HTMLResponse("<h1>Unknown sign-in request</h1>", status_code = 400)
    client, params = pending
    if request.query_params.get("allow") != "1":
        return RedirectResponse(
            construct_redirect_uri(
                str(params.redirect_uri), error = "access_denied", state = params.state
            ),
            status_code = 302,
        )
    approved = await InMemoryOAuthProvider.authorize(provider, client, params)
    return RedirectResponse(approved, status_code = 302)


@server.custom_route("/admin/revoke", methods = ["POST"])
async def revoke(request: Request):
    provider.access_tokens.clear()
    provider.refresh_tokens.clear()
    return JSONResponse({"revoked": True})


@server.custom_route("/admin/stats", methods = ["GET"])
async def stats(request: Request):
    return JSONResponse(
        {
            "clients": [
                {"id": c.client_id, "redirect_uris": [str(u) for u in c.redirect_uris or []]}
                for c in provider.clients.values()
            ],
            "sign_ins": provider.sign_ins,
            "access_tokens": len(provider.access_tokens),
        }
    )


if __name__ == "__main__":
    server.run(transport = "http", host = "127.0.0.1", port = PORT, path = "/mcp", show_banner = False)
