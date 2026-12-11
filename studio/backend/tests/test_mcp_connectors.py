# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from starlette.requests import Request

from core.inference import mcp_client, mcp_connectors
from models.mcp_servers import McpOAuthStart, McpServerCreate, McpServerUpdate
from routes import mcp_servers as routes
from storage import mcp_servers_db

FIXTURE = Path(__file__).parent / "fixtures" / "mcp_oauth_consent_server.py"
CALLBACK = "http://127.0.0.1:8888/api/mcp/servers/oauth/callback"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope = "module")
def oauth_server():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(FIXTURE), f"--port={port}"],
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            httpx.get(f"{base}/admin/stats", timeout = 1)
            break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.skip("OAuth fixture server did not start")
    yield base
    proc.kill()
    proc.wait(timeout = 10)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_servers_db, "_schema_ready", set())
    monkeypatch.setattr(mcp_client, "_oauth_token_store", None)
    mcp_client._tool_cache.clear()
    mcp_client._probe_cooloff_until.clear()
    yield
    asyncio.run(mcp_connectors.shutdown_flows())
    mcp_client._tool_cache.clear()


def _create(url: str, **extra) -> str:
    row = asyncio.run(
        routes.create_mcp_server(
            McpServerCreate(
                display_name = "Acme", url = url, use_oauth = True, oauth_flow = "web", **extra
            ),
            current_subject = "u",
        )
    )
    return row.id


def _approve(
    authorization_url: str,
    base: str,
    allow: bool = True,
) -> dict:
    with httpx.Client(follow_redirects = False, timeout = 10) as client:
        consent = client.get(authorization_url).headers["location"]
        request_id = parse_qs(urlsplit(consent).query)["request"][0]
        answer = client.get(
            f"{base}/consent/answer", params = {"request": request_id, "allow": "1" if allow else "0"}
        )
    redirect = answer.headers["location"]
    assert redirect.startswith(CALLBACK)
    return {k: v[0] for k, v in parse_qs(urlsplit(redirect).query).items()}


async def _sign_in(
    server_id: str,
    base: str,
    allow: bool = True,
):
    flow = await routes.start_oauth_sign_in(
        server_id, McpOAuthStart(callback_url = CALLBACK), current_subject = "u"
    )
    assert flow["status"] == "waiting"
    assert urlsplit(flow["authorization_url"]).query
    params = await asyncio.to_thread(_approve, flow["authorization_url"], base, allow)
    live = mcp_connectors.get_flow(flow["flow_id"])
    mcp_connectors.complete_callback(live, params)
    await asyncio.wait_for(live.task, 30)
    return live


def test_catalog_entries_are_unique_remote_and_complete():
    entries = mcp_connectors.catalog()
    ids = [entry["id"] for entry in entries]
    assert len(ids) == len(set(ids))
    assert {"linear", "notion", "github", "context7"} <= set(ids)
    for entry in entries:
        assert entry["url"].startswith("https://"), entry["id"]
        assert entry["auth"] in ("oauth", "token", "none")
        assert entry["category"] in ("popular", "google", "developer", "work")
        if entry["auth"] == "token":
            assert entry["token_header"]


def test_google_needs_a_client_unless_the_operator_set_one(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GOOGLE_MCP_CLIENT_ID", raising = False)
    gmail = next(e for e in mcp_connectors.catalog() if e["id"] == "gmail")
    assert gmail["needs_client"] is True
    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_ID", "operator-id")
    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_SECRET", "operator-secret")
    gmail = next(e for e in mcp_connectors.catalog() if e["id"] == "gmail")
    assert gmail["needs_client"] is False
    kwargs = mcp_client.oauth_client_kwargs(
        {"use_oauth": 1, "oauth_flow": "web", "connector_id": "gmail", "url": gmail["url"]}
    )
    assert kwargs["oauth_client_id"] == "operator-id"
    assert kwargs["oauth_client_secret"] == "operator-secret"
    assert "https://www.googleapis.com/auth/gmail.readonly" in kwargs["oauth_scopes"]
    assert kwargs["oauth_flow"] == "web"
    own = mcp_client.oauth_client_kwargs(
        {
            "use_oauth": 1,
            "connector_id": "gmail",
            "oauth_client_id": "mine",
            "oauth_client_secret": "s",
        }
    )
    assert own["oauth_client_id"] == "mine"


@pytest.mark.parametrize(
    "value",
    [
        "http://127.0.0.1:8888/api/mcp/servers/oauth/callback",
        "https://studio.example.com/proxy/8888/api/mcp/servers/oauth/callback",
    ],
)
def test_callback_url_accepts_studio_addresses(value):
    assert mcp_connectors.validate_callback_url(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "https://evil.example/collect",
        "javascript:alert(1)",
        "http://127.0.0.1:8888/api/mcp/servers/oauth/callback?x=1",
        "http://user:pw@127.0.0.1/api/mcp/servers/oauth/callback",
        "",
    ],
)
def test_callback_url_rejects_other_addresses(value):
    with pytest.raises(ValueError):
        mcp_connectors.validate_callback_url(value)


def test_sign_in_required_is_found_inside_exception_groups():
    inner = mcp_client.McpSignInRequired()
    try:
        raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        group = BaseExceptionGroup("tasks", [ValueError("x"), wrapped])
    assert mcp_client.sign_in_required(group) is inner
    assert mcp_client.sign_in_required(ValueError("no")) is None


def test_web_rows_do_not_wait_minutes_for_a_browser():
    assert mcp_client.probe_timeout("https://x/mcp", True, "web") < 30
    assert mcp_client.probe_timeout("https://x/mcp", True, None) > 300


def test_unknown_connector_is_refused(studio):
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            routes.create_mcp_server(
                McpServerCreate(display_name = "x", url = "https://x.example/mcp", connector_id = "nope"),
                current_subject = "u",
            )
        )
    assert caught.value.status_code == 400


def test_full_web_sign_in_lists_tools_and_saves_the_account(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    server_id = _create(url, connector_id = None)

    state = asyncio.run(routes.list_auth_state(current_subject = "u"))
    assert [s.state for s in state] == ["signed_out"]

    clients_before = len(httpx.get(f"{oauth_server}/admin/stats").json()["clients"])
    started = time.monotonic()
    probe = asyncio.run(routes.refresh_mcp_server_tools(server_id, current_subject = "u"))
    assert probe.ok is False and "Sign in" in probe.error
    assert time.monotonic() - started < 10
    assert len(httpx.get(f"{oauth_server}/admin/stats").json()["clients"]) == clients_before

    flow = asyncio.run(_sign_in(server_id, oauth_server))
    assert flow.status == "connected" and flow.tool_count == 3

    registered = httpx.get(f"{oauth_server}/admin/stats").json()["clients"]
    assert any(CALLBACK in client["redirect_uris"] for client in registered)
    assert [t["name"] for t in mcp_client.get_cached_tools(server_id)] == [
        "whoami",
        "list_issues",
        "delete_project",
    ]
    state = asyncio.run(routes.list_auth_state(current_subject = "u"))
    assert [s.state for s in state] == ["signed_in"]
    assert mcp_servers_db.get_server(server_id)["oauth_flow"] == "web"

    probe = asyncio.run(routes.refresh_mcp_server_tools(server_id, current_subject = "u"))
    assert probe.ok and probe.tool_count == 3

    tools = routes.list_mcp_server_tools(server_id, current_subject = "u")
    summary = {tool["name"]: tool for tool in tools}
    assert summary["whoami"]["readOnly"] is True
    assert summary["whoami"]["title"] == "Who am I"
    assert summary["delete_project"]["destructive"] is True

    out = mcp_client.call_tool_sync(
        url,
        None,
        "whoami",
        {},
        timeout = 20,
        use_oauth = True,
        **mcp_client.oauth_client_kwargs(mcp_servers_db.get_server(server_id)),
    )
    assert "signed in as test-user" in out


def test_disabled_tools_never_reach_the_model(studio, oauth_server):
    from core.inference import tools as tools_module

    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    row = asyncio.run(
        routes.update_mcp_server(
            server_id, McpServerUpdate(disabled_tools = ["delete_project"]), current_subject = "u"
        )
    )
    assert row.disabled_tools == ["delete_project"]
    server = mcp_servers_db.get_server(server_id)
    names = [tool["name"] for tool in tools_module._catalog_tools(server)]
    assert names == ["whoami", "list_issues"]
    assert tools_module._mcp_cached_tool(server, "delete_project") is None
    specs, _ = tools_module.cached_mcp_tools()
    assert not any(spec["function"]["name"].endswith("__delete_project") for spec in specs)
    refused = tools_module.execute_tool(
        f"mcp__{server_id}__delete_project", {"project": "ACME"}, timeout = 10
    )
    assert "turned off" in refused

    asyncio.run(
        routes.update_mcp_server(server_id, McpServerUpdate(disabled_tools = []), current_subject = "u")
    )
    assert mcp_servers_db.get_server(server_id)["disabled_tools_json"] is None


def test_declined_sign_in_fails_with_a_plain_message(studio, oauth_server):
    server_id = _create(f"{oauth_server}/mcp")
    flow = asyncio.run(_sign_in(server_id, oauth_server, allow = False))
    assert flow.status == "failed"
    assert flow.error == "You declined access to Acme."


def test_cancel_and_unknown_state(studio, oauth_server):
    server_id = _create(f"{oauth_server}/mcp")

    async def run():
        flow = await routes.start_oauth_sign_in(
            server_id, McpOAuthStart(callback_url = CALLBACK), current_subject = "u"
        )
        await routes.cancel_oauth_flow(flow["flow_id"], current_subject = "u")
        live = mcp_connectors.get_flow(flow["flow_id"])
        await asyncio.sleep(0.1)
        return live.status

    assert asyncio.run(run()) == "cancelled"

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/mcp/servers/oauth/callback",
        "query_string": b"code=x&state=unknown",
        "headers": [],
    }
    response = asyncio.run(routes.oauth_callback(Request(scope)))
    body = response.body.decode()
    assert "This sign-in has expired" in body
    csp = response.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src 'nonce-" in csp
    nonce = csp.split("'nonce-", 1)[1].split("'", 1)[0]
    assert f'nonce="{nonce}"' in body


def test_revoked_sign_in_asks_again_and_drops_the_dead_token(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    server_id = _create(url)
    asyncio.run(_sign_in(server_id, oauth_server))
    httpx.post(f"{oauth_server}/admin/revoke")

    started = time.monotonic()
    out = mcp_client.call_tool_sync(
        url,
        None,
        "whoami",
        {},
        timeout = 60,
        use_oauth = True,
        **mcp_client.oauth_client_kwargs(mcp_servers_db.get_server(server_id)),
    )
    assert "Sign in to this connector first" in out
    assert time.monotonic() - started < 20
    state = asyncio.run(routes.list_auth_state(current_subject = "u"))
    assert [s.state for s in state] == ["signed_out"]

    flow = asyncio.run(_sign_in(server_id, oauth_server))
    assert flow.status == "connected"


def test_sign_out_clears_the_account(studio, oauth_server):
    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    asyncio.run(routes.sign_out_mcp_server(server_id, current_subject = "u"))
    state = asyncio.run(routes.list_auth_state(current_subject = "u"))
    assert [s.state for s in state] == ["signed_out"]
    assert mcp_client.get_cached_tools(server_id) is None


def test_a_new_studio_address_registers_a_new_client(studio, oauth_server):
    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    other = "http://192.168.1.20:8888/api/mcp/servers/oauth/callback"

    async def start():
        flow = await routes.start_oauth_sign_in(
            server_id, McpOAuthStart(callback_url = other, fresh = True), current_subject = "u"
        )
        return flow["authorization_url"]

    authorization_url = asyncio.run(start())
    assert parse_qs(urlsplit(authorization_url).query)["redirect_uri"] == [other]


def test_api_keys_cannot_start_a_sign_in(studio, oauth_server):
    from fastapi import HTTPException

    server_id = _create(f"{oauth_server}/mcp")
    with pytest.raises(HTTPException) as caught:
        asyncio.run(
            routes.start_oauth_sign_in(
                server_id,
                McpOAuthStart(callback_url = CALLBACK),
                current_subject = "u",
                via_api_key = True,
            )
        )
    assert caught.value.status_code == 403


def test_callback_page_does_not_echo_untrusted_text():
    page = mcp_connectors.callback_page("<b>x</b>", "<script>y</script>", False, None, "n")
    assert "<b>x</b>" not in page and "&lt;script&gt;" in page
    assert json.dumps({"type": "unsloth-mcp-oauth", "flowId": None, "ok": False}) in page


def test_another_account_cannot_see_or_cancel_a_sign_in(studio, oauth_server):
    from utils.account_context import AccountContext, bind_account, reset_account

    server_id = _create(f"{oauth_server}/mcp")

    async def run():
        flow = await routes.start_oauth_sign_in(
            server_id, McpOAuthStart(callback_url = CALLBACK), current_subject = "u"
        )
        token = bind_account(AccountContext(account_id = "someone-else", username = "eve"))
        try:
            hidden = mcp_connectors.get_flow(flow["flow_id"])
            mcp_connectors.cancel_server_flows(server_id)
        finally:
            reset_account(token)
        return hidden, mcp_connectors.get_flow(flow["flow_id"]).status

    hidden, status = asyncio.run(run())
    assert hidden is None
    assert status == "waiting"


def test_a_secret_the_server_issued_is_sent_the_way_it_accepts():
    from types import SimpleNamespace

    from mcp.shared.auth import OAuthClientInformationFull

    def info(secret, method):
        return OAuthClientInformationFull(
            client_id = "c",
            client_secret = secret,
            token_endpoint_auth_method = method,
            redirect_uris = [CALLBACK],
        )

    secret_only = SimpleNamespace(
        token_endpoint_auth_methods_supported = ["client_secret_basic", "client_secret_post"]
    )
    issued = info("s", "none")
    mcp_client._issued_secret_method(issued, secret_only)
    assert issued.token_endpoint_auth_method == "client_secret_basic"

    post_only = SimpleNamespace(token_endpoint_auth_methods_supported = ["client_secret_post"])
    issued = info("s", None)
    mcp_client._issued_secret_method(issued, post_only)
    assert issued.token_endpoint_auth_method == "client_secret_post"

    public = SimpleNamespace(token_endpoint_auth_methods_supported = ["none", "client_secret_post"])
    issued = info("s", "none")
    mcp_client._issued_secret_method(issued, public)
    assert issued.token_endpoint_auth_method == "none"

    no_secret = info(None, "none")
    mcp_client._issued_secret_method(no_secret, secret_only)
    assert no_secret.token_endpoint_auth_method == "none"


def test_only_a_read_only_tool_is_used_to_ask_for_a_sign_in():
    def tool(
        name,
        read_only = None,
        required = (),
    ):
        notes = {} if read_only is None else {"readOnlyHint": read_only}
        return {"name": name, "annotations": notes, "inputSchema": {"required": list(required)}}

    tools = [
        tool("delete_everything"),
        tool("update_values", read_only = False),
        tool("get_values", read_only = True, required = ("spreadsheetId", "range")),
        tool("get_spreadsheet", read_only = True, required = ("spreadsheetId",)),
    ]
    assert mcp_connectors.read_only_probe(tools) == "get_spreadsheet"
    assert mcp_connectors.read_only_probe([tool("delete_everything")]) is None
    snake = [{"name": "list", "annotations": {"read_only_hint": True}}]
    assert mcp_connectors.read_only_probe(snake) == "list"


def test_one_google_client_is_entered_once_for_every_google_app(studio):
    first = asyncio.run(
        routes.create_mcp_server(
            McpServerCreate(
                display_name = "Gmail",
                url = "https://gmailmcp.googleapis.com/mcp/v1",
                use_oauth = True,
                oauth_flow = "web",
                connector_id = "gmail",
                oauth_client_id = "team.apps.googleusercontent.com",
                oauth_client_secret = "s3cret",
            ),
            current_subject = "u",
        )
    )
    second = asyncio.run(
        routes.create_mcp_server(
            McpServerCreate(
                display_name = "Google Sheets",
                url = "https://sheetsmcp.googleapis.com/mcp/v1",
                use_oauth = True,
                oauth_flow = "web",
                connector_id = "google-sheets",
                oauth_client_id = "team.apps.googleusercontent.com",
            ),
            current_subject = "u",
        )
    )
    assert first.has_oauth_client_secret and second.has_oauth_client_secret
    assert mcp_servers_db.get_server(second.id)["oauth_client_secret"] == "s3cret"
    other = asyncio.run(
        routes.create_mcp_server(
            McpServerCreate(
                display_name = "Custom",
                url = "https://example.com/mcp",
                use_oauth = True,
                oauth_client_id = "team.apps.googleusercontent.com",
            ),
            current_subject = "u",
        )
    )
    assert not other.has_oauth_client_secret
