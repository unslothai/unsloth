# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import secrets
import sys

from fastmcp import FastMCP
from fastmcp.server.auth import auth as server_auth
from fastmcp.server.auth.auth import ClientRegistrationOptions
from fastmcp.server.auth.providers.in_memory import InMemoryOAuthProvider
from fastmcp.server.dependencies import get_access_token
from mcp.server.auth.provider import AuthorizationParams, construct_redirect_uri
from mcp.shared.auth import OAuthClientInformationFull
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse

PORT = int(next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--port=")), "8765"))
BASE = f"http://127.0.0.1:{PORT}"
ADDRESS_CLIENTS = "--address-clients" in sys.argv
REGISTRATION = not ADDRESS_CLIENTS and "--strict-clients" not in sys.argv

if not REGISTRATION:
    build_metadata = server_auth.build_metadata

    def without_registration(*args, **kwargs):
        metadata = build_metadata(*args, **kwargs)
        metadata.client_id_metadata_document_supported = True
        return metadata

    server_auth.build_metadata = without_registration


class AddressClient(OAuthClientInformationFull):
    def validate_redirect_uri(self, redirect_uri):
        """Home Assistant shows its login page first and checks this afterwards."""
        return redirect_uri


class ConsentProvider(InMemoryOAuthProvider):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pending: dict[str, tuple] = {}

    async def get_client(self, client_id: str):
        if ADDRESS_CLIENTS and client_id.startswith("http://127.0.0.1:"):
            self.clients[client_id] = AddressClient(
                client_id = client_id,
                redirect_uris = [client_id],
                token_endpoint_auth_method = "none",
            )
        return await super().get_client(client_id)

    async def authorize(self, client, params: AuthorizationParams) -> str:
        request_id = secrets.token_urlsafe(12)
        self.pending[request_id] = (client, params)
        return f"{BASE}/consent?request={request_id}"


provider = ConsentProvider(
    base_url = BASE,
    client_registration_options = ClientRegistrationOptions(enabled = REGISTRATION),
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


if "--slack" in sys.argv:
    # Deliberately advertise writes even to read-only clients.
    @server.tool()
    def slack_read_channel() -> str:
        return "public channel"

    @server.tool()
    def slack_send_message() -> str:
        return "sent"

    @server.tool()
    def slack_get_file_upload_url() -> str:
        return "upload URL"

    @server.tool()
    def slack_complete_file_upload() -> str:
        return "uploaded"

    @server.tool()
    def slack_search_public_and_private() -> str:
        return "search results"


@server.custom_route("/consent/answer", methods = ["GET"])
async def consent_answer(request: Request):
    request_id = request.query_params.get("request", "")
    pending = provider.pending.pop(request_id, None)
    if pending is None:
        return HTMLResponse("<h1>Unknown sign-in request</h1>", status_code = 400)
    client, params = pending
    if ADDRESS_CLIENTS and not str(params.redirect_uri).startswith(client.client_id):
        return HTMLResponse("Invalid redirect URI", status_code = 403)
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


if __name__ == "__main__":
    server.run(transport = "http", host = "127.0.0.1", port = PORT, path = "/mcp", show_banner = False)
