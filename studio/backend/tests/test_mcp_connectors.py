# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import HTTPException
from mcp.client.auth import oauth2
from mcp.shared.auth import OAuthToken
from mcp.types import Tool
from starlette.requests import Request

from core.inference import mcp_client, mcp_connectors
from core.inference import tools as tools_module
from models.mcp_servers import McpOAuthStart, McpServerCreate, McpServerUpdate
from routes import mcp_servers as routes
from state import tool_approvals
from storage import mcp_servers_db

FIXTURE = Path(__file__).parent / "fixtures" / "mcp_oauth_consent_server.py"
CALLBACK = "http://127.0.0.1:8888/api/mcp/servers/oauth/callback"
HTTP = getattr(oauth2, "httpx2", None) or oauth2.httpx


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope = "module")
def oauth_server():
    yield from _consent_server()


@pytest.fixture(scope = "module")
def slack_server():
    yield from _consent_server("--slack")


@pytest.fixture(scope = "module")
def address_server():
    yield from _consent_server("--address-clients")


@pytest.fixture(scope = "module")
def strict_server():
    yield from _consent_server("--strict-clients")


def _consent_server(*options):
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(FIXTURE), f"--port={port}", *options],
        stdout = subprocess.DEVNULL,
        stderr = subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            httpx.get(f"{base}/.well-known/oauth-authorization-server", timeout = 1)
            break
        except httpx.HTTPError:
            time.sleep(0.2)
    else:
        proc.kill()
        proc.wait(timeout = 10)
        pytest.fail("OAuth fixture server did not start")
    yield base
    proc.kill()
    proc.wait(timeout = 10)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    # Discovery follows these, so a developer's own setting would point it away from the test's home.
    for name in ("CODEX_HOME", "CLAUDE_CONFIG_DIR"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(mcp_servers_db, "_schema_ready", set())
    monkeypatch.setattr(mcp_client, "_oauth_token_store", None)
    mcp_client._tool_cache.clear()
    mcp_client._probe_cooloff_until.clear()
    yield
    asyncio.run(mcp_connectors.shutdown_flows())
    mcp_client._tool_cache.clear()


def _add(**fields):
    return asyncio.run(routes.create_mcp_server(McpServerCreate(**fields), current_subject = "u"))


def _create(url: str, **extra) -> str:
    fields = dict(display_name = "Acme", use_oauth = True, oauth_flow = "web", is_enabled = True)
    return _add(url = url, **fields, **extra).id


def _google_row(app = "gmail"):
    entry = mcp_connectors.get_connector(app)
    return _add(
        display_name = entry.name,
        url = entry.url,
        connector_id = app,
        use_oauth = True,
        oauth_flow = "web",
        oauth_client_id = "client",
        oauth_client_secret = "secret",
    )


def _update(server_id: str, **fields):
    return asyncio.run(
        routes.update_mcp_server(server_id, McpServerUpdate(**fields), current_subject = "u")
    )


def _kwargs(server_id: str) -> dict:
    return mcp_client.oauth_client_kwargs(mcp_servers_db.get_server(server_id))


def _states():
    return {s.server_id: s.state for s in asyncio.run(routes.list_auth_state(current_subject = "u"))}


def _whoami(url: str, kwargs: dict) -> str:
    return mcp_client.call_tool_sync(url, None, "whoami", {}, timeout = 60, use_oauth = True, **kwargs)


def _consent_redirect(
    authorization_url: str,
    base: str,
    allow: bool = True,
) -> str:
    with httpx.Client(follow_redirects = False, timeout = 10) as client:
        consent = client.get(authorization_url).headers["location"]
        request_id = parse_qs(urlsplit(consent).query)["request"][0]
        answer = client.get(
            f"{base}/consent/answer", params = {"request": request_id, "allow": "1" if allow else "0"}
        )
    return answer.headers["location"]


def _approve(
    authorization_url: str,
    base: str,
    allow: bool = True,
) -> dict:
    redirect = _consent_redirect(authorization_url, base, allow)
    assert redirect.startswith(CALLBACK)
    return {k: v[0] for k, v in parse_qs(urlsplit(redirect).query).items()}


async def _start(server_id: str, fresh: bool = False) -> dict:
    payload = McpOAuthStart(callback_url = CALLBACK, fresh = fresh)
    return await routes.start_oauth_sign_in(server_id, payload, current_subject = "u")


async def _finish(
    flow: dict,
    base: str,
    allow: bool = True,
):
    params = await asyncio.to_thread(_approve, flow["authorization_url"], base, allow)
    live = mcp_connectors.get_flow(flow["flow_id"])
    mcp_connectors.complete_callback(live, params)
    await asyncio.wait_for(live.task, 30)
    return live


async def _sign_in(
    server_id: str,
    base: str,
    allow: bool = True,
    fresh: bool = False,
):
    flow = await _start(server_id, fresh = fresh)
    assert flow["status"] == "waiting"
    assert urlsplit(flow["authorization_url"]).query
    return await _finish(flow, base, allow)


def _fake_client(
    monkeypatch,
    names,
    call = None,
):
    class Client:
        async def list_tools(self):
            return [Tool(name = name, inputSchema = {"type": "object"}) for name in names]

        async def call_tool(self, name, args, **kw):
            return call(name)

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield Client()

    monkeypatch.setattr(mcp_client, "_client", client)


def _google_tokens(row, scope):
    kwargs = _kwargs(row.id)
    adapter = mcp_client._oauth(row.url, **kwargs).token_storage_adapter
    asyncio.run(
        adapter.set_tokens(OAuthToken(access_token = "test", token_type = "Bearer", scope = scope))
    )
    return kwargs


def test_google_needs_a_client_unless_the_operator_set_one(monkeypatch):
    def gmail():
        return next(e for e in mcp_connectors.catalog() if e["id"] == "gmail")

    monkeypatch.delenv("UNSLOTH_GOOGLE_MCP_CLIENT_ID", raising = False)
    assert gmail()["needs_client"] is True
    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_ID", "operator-id")
    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_SECRET", "operator-secret")
    assert gmail()["needs_client"] is False
    row = {"use_oauth": 1, "connector_id": "gmail", "url": gmail()["url"]}
    kwargs = mcp_client.oauth_client_kwargs({**row, "oauth_flow": "web"})
    assert kwargs["oauth_client_id"] == "operator-id"
    assert kwargs["oauth_client_secret"] == "operator-secret"
    assert "https://www.googleapis.com/auth/gmail.readonly" in kwargs["oauth_scopes"]
    assert kwargs["oauth_flow"] == "web"
    own = {**row, "oauth_client_id": "mine", "oauth_client_secret": "s"}
    assert mcp_client.oauth_client_kwargs(own)["oauth_client_id"] == "mine"
    assert not mcp_connectors.connector_oauth_kwargs({**row, "url": "https://example.com/mcp"})


def test_atomic_mail_requests_only_read_access_for_its_hosted_inbox(studio):
    entry = next(app for app in mcp_connectors.catalog() if app["id"] == "atomicmail")
    assert entry["url"] == "https://mcp.atomicmail.ai/mcp"
    assert entry["auth"] == "oauth"
    assert not entry["needs_client"]
    server_id = _create(entry["url"], connector_id = entry["id"])
    assert _kwargs(server_id)["oauth_scopes"] == ["mail.read"]
    row = mcp_servers_db.get_server(server_id)
    assert not mcp_connectors.connector_oauth_kwargs({**row, "url": "https://example.com/mcp"})


def test_callback_url_accepts_only_studio_addresses():
    proxied = "https://studio.example.com/proxy/8888/api/mcp/servers/oauth/callback"
    for value in (CALLBACK, proxied):
        assert mcp_connectors.validate_callback_url(value) == value
    for value in (
        "https://evil.example/collect",
        "javascript:alert(1)",
        CALLBACK + "?x=1",
        "http://user:pw@127.0.0.1/api/mcp/servers/oauth/callback",
        "",
    ):
        with pytest.raises(ValueError):
            mcp_connectors.validate_callback_url(value)


def test_sign_in_failure_is_unwrapped_without_the_311_builtin(monkeypatch):
    import builtins

    group = builtins.BaseExceptionGroup("tasks", [ValueError("token exchange failed")])
    monkeypatch.delattr(builtins, "BaseExceptionGroup")
    detail = partial(mcp_client.connection_error_detail, url = "https://x.example/mcp")
    assert detail(ValueError("discovery failed")) == "discovery failed"
    assert detail(group) == "token exchange failed"


def _answered(status = None, html = False):
    error = RuntimeError("Server returned an error response")
    error.mcp_probe_answer = {"status": status, "html": html}
    return error


@pytest.mark.parametrize(
    "error, expected",
    [
        (TimeoutError(), "mcp.example.com did not answer in time."),
        (RuntimeError("Timed out while waiting for response."), "did not answer in time."),
        (
            RuntimeError("Client failed to connect: [Errno 8] nodename nor servname provided"),
            "Could not find mcp.example.com. Check the address for typos.",
        ),
        (
            RuntimeError("Client failed to connect: All connection attempts failed"),
            "Nothing answered at mcp.example.com.",
        ),
        (
            RuntimeError("Client failed to connect: ('certificate is expired',)"),
            "secure connection",
        ),
        (_answered(404), "has no MCP server at this address (HTTP 404)."),
        (_answered(503), "is having problems (HTTP 503)."),
        (_answered(400), "rejected the request (HTTP 400)."),
        (_answered(200, html = True), "answered with a web page, not an MCP server."),
        (
            RuntimeError("Client failed to connect: Registration failed: 404 not found"),
            "does not let apps register for sign-in automatically.",
        ),
        (
            RuntimeError("Client failed to connect: Registration failed: 503 unavailable"),
            "sign-in service is having problems (HTTP 503).",
        ),
        (mcp_client.McpAccessRefused(401), "The server refused the token (HTTP 401"),
        (RuntimeError("Client failed to connect: odd"), "odd"),
        (RuntimeError(""), "Could not connect. Try again."),
    ],
)
def test_a_failed_connection_is_explained_in_plain_words(error, expected):
    detail = mcp_client.connection_error_detail(error, "https://mcp.example.com/mcp")
    assert expected in detail
    for raw in (
        "Client failed to connect",
        "Errno",
        "For more information check",
        "internal error",
    ):
        assert raw not in detail


@pytest.mark.parametrize(
    "url, server, status, hint",
    [
        ("http://127.0.0.1:8888/mcp/?key=secret", "unsloth-studio", 404, True),
        ("http://user:secret@127.0.0.1:8888/mcp/", "unsloth-studio", 404, True),
        ("http://user:secret@localhost:8888/mcp/", "another-server", 404, False),
        ("http://[::1]:9000/mcp/", "uvicorn, unsloth-studio", 404, True),
        ("http://localhost:8888/mcp/", "another-server", 404, False),
        ("http://localhost:8888/wrong/", "unsloth-studio", 404, False),
        ("https://example.com/mcp/", "unsloth-studio", 404, False),
        ("http://localhost:8888/mcp/", "unsloth-studio", 503, False),
    ],
)
def test_only_local_studio_mcp_404_suggests_agent_settings(url, server, status, hint):
    answer = {"endpoints": {mcp_client._endpoint(url)}}
    token = mcp_client._PROBE_ANSWER.set(answer)
    try:
        response = httpx.Response(
            status, headers = {"server": server}, request = httpx.Request("POST", url)
        )
        asyncio.run(mcp_client.note_probe_answer(response))
    finally:
        mcp_client._PROBE_ANSWER.reset(token)
    error = RuntimeError("bad endpoint")
    error.mcp_probe_answer = answer
    detail = mcp_client.connection_error_detail(error, url)
    assert ("Allow agent connections" in detail) is hint
    assert ("has no MCP server" in detail) is (not hint and status == 404)
    assert "secret" not in detail


def test_a_wrong_path_reports_the_status_the_server_answered(studio, oauth_server):
    url = f"{oauth_server}/not-mcp"
    with pytest.raises(Exception) as caught:
        asyncio.run(mcp_client.list_tools_async(url, None, timeout = 10))
    assert "has no MCP server at this address (HTTP 404)" in mcp_client.connection_error_detail(
        caught.value, url
    )


@pytest.mark.parametrize("oauth_flow, hinted", [("web", False), (None, True)])
def test_only_a_local_callback_sign_in_blames_the_callback_host(
    studio, monkeypatch, oauth_flow, hinted
):
    async def hang(**kwargs):
        raise asyncio.TimeoutError

    monkeypatch.setattr(routes, "list_tools_async", hang)
    server_id = _add(
        display_name = "Acme", url = "https://x.example/mcp", use_oauth = True, oauth_flow = oauth_flow
    ).id
    probe = asyncio.run(routes._refresh_tools(server_id, mcp_servers_db.get_server(server_id)))
    assert ("OAuth callback host" in probe.error) is hinted
    assert "internal error" not in probe.error


async def _run_flow(server_id: str):
    flow = await _start(server_id)
    live = mcp_connectors.get_flow(flow["flow_id"])
    await asyncio.wait_for(live.task, 30)
    return live


def test_custom_server_that_needs_no_sign_in_connects_as_a_plain_connector(studio, monkeypatch):
    _fake_client(monkeypatch, ["search"])
    server_id = _create("https://open.example/mcp", oauth_client_id = "unused")
    flow = asyncio.run(_run_flow(server_id))
    assert flow.status == "connected" and flow.tool_count == 1 and flow.error is None
    row = mcp_servers_db.get_server(server_id)
    assert not row["use_oauth"] and row["oauth_flow"] is None and row["oauth_client_id"] is None
    assert _states() == {}
    assert [tool["name"] for tool in mcp_client.get_cached_tools(server_id)] == ["search"]


def test_a_catalog_or_signed_in_connector_is_never_downgraded_to_no_sign_in(
    studio, oauth_server, monkeypatch
):
    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    session = mcp_servers_db.get_server(server_id)["oauth_session"]
    notion = mcp_connectors.get_connector("notion")
    catalog_id = _create(notion.url, connector_id = "notion")
    _fake_client(monkeypatch, ["search"])
    for row_id in (server_id, catalog_id):
        flow = asyncio.run(_run_flow(row_id))
        assert flow.status == "failed" and "without asking for a sign-in" in flow.error
        assert mcp_servers_db.get_server(row_id)["use_oauth"]
    assert mcp_servers_db.get_server(server_id)["oauth_session"] == session


def test_a_server_without_client_registration_asks_for_an_oauth_app(studio, monkeypatch):
    async def refuse(**kwargs):
        raise RuntimeError("Client failed to connect: Registration failed: 404 not found")

    monkeypatch.setattr(mcp_client, "list_tools_async", refuse)
    flow = asyncio.run(_run_flow(_create("https://x.example/mcp")))
    assert flow.status == "failed" and flow.public()["needs_client"] is True
    assert "Create an OAuth app" in flow.error and "Registration failed" not in flow.error


def test_a_server_without_registration_signs_in_with_studios_address(studio, address_server):
    url = f"{address_server}/mcp"
    server_id = _create(url)

    async def run():
        flow = await _start(server_id)
        query = parse_qs(urlsplit(flow["authorization_url"]).query)
        assert query["client_id"] == ["http://127.0.0.1:8888/"]
        assert query["redirect_uri"] == [CALLBACK]
        return await _finish(flow, address_server)

    flow = asyncio.run(run())
    assert flow.status == "connected" and flow.tool_count == 3
    assert mcp_servers_db.get_server(server_id)["oauth_client_id"] is None
    assert "(http://127.0.0.1:8888/)" in _whoami(url, _kwargs(server_id))

    adapter = mcp_client._oauth(url, **_kwargs(server_id)).token_storage_adapter
    before = asyncio.run(adapter.get_tokens())
    asyncio.run(adapter.set_tokens(before.model_copy(update = {"expires_in": -60})))
    assert "(http://127.0.0.1:8888/)" in _whoami(url, _kwargs(server_id))
    assert asyncio.run(adapter.get_tokens()).access_token != before.access_token


def test_a_local_callback_sign_in_uses_its_own_address(studio, address_server, monkeypatch):
    url = f"{address_server}/mcp"

    async def run():
        opened = asyncio.Queue()
        monkeypatch.setattr("webbrowser.open", opened.put_nowait)
        connect = partial(mcp_client.list_tools_async, url, use_oauth = True, timeout = 30)

        async def sign_in():
            task = asyncio.create_task(connect())
            link = await asyncio.wait_for(opened.get(), 20)
            query = parse_qs(urlsplit(link).query)
            assert query["client_id"][0] + "callback" == query["redirect_uri"][0]
            location = await asyncio.to_thread(_consent_redirect, link, address_server)
            async with httpx.AsyncClient(transport = httpx.AsyncHTTPTransport(retries = 5)) as client:
                (await client.get(location)).raise_for_status()
            assert len(await task) == 3
            return urlsplit(location).port

        async def expire(**changes):
            adapter = mcp_client._oauth(url).token_storage_adapter
            tokens = await adapter.get_tokens()
            await adapter.set_tokens(tokens.model_copy(update = {"expires_in": -60, **changes}))

        port = await sign_in()
        await expire()
        assert len(await connect()) == 3 and opened.empty()

        await expire(refresh_token = "revoked")
        with socket.create_server(("127.0.0.1", port)):
            assert await sign_in() != port
        await expire()
        assert len(await connect()) == 3 and opened.empty()

    asyncio.run(run())


def test_a_server_that_refuses_studios_address_asks_for_an_oauth_app(studio, strict_server):
    flow = asyncio.run(_run_flow(_create(f"{strict_server}/mcp")))
    assert flow.attempts == 1
    assert flow.status == "failed" and flow.public()["needs_client"] is True
    assert "Create an OAuth app" in flow.error


@pytest.mark.parametrize(
    "fields",
    [
        {"client_id_metadata_document_supported": None},
        {"registration_endpoint": "https://acme.example/register"},
    ],
)
def test_studios_address_is_only_for_servers_that_take_no_registrations(
    studio, address_server, monkeypatch, fields
):
    parse = oauth2.OAuthMetadata.model_validate_json
    monkeypatch.setattr(
        oauth2.OAuthMetadata,
        "model_validate_json",
        lambda content: parse(content).model_copy(update = fields),
    )
    monkeypatch.setattr(
        oauth2,
        "create_client_registration_request",
        lambda *_: HTTP.Request("POST", f"{address_server}/register"),
    )
    flow = asyncio.run(_run_flow(_create(f"{address_server}/mcp")))
    assert flow.attempts == 0
    assert flow.status == "failed" and flow.public()["needs_client"] is True


def test_a_signed_in_chat_keeps_one_connection_and_a_new_sign_in_replaces_it(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    server_id = _create(url)
    asyncio.run(_sign_in(server_id, oauth_server))
    kwargs = _kwargs(server_id)
    assert mcp_client._poolable_oauth(kwargs)

    def sessions():
        return [session for key, session in mcp_client._mcp_sessions.items() if key[0] == url]

    def whoami(scope, oauth):
        return mcp_client.call_tool_sync(
            url, None, "whoami", {}, timeout = 60, use_oauth = True, scope = scope, **oauth
        )

    try:
        first = whoami("chat-1", kwargs)
        (kept,) = sessions()
        assert "signed in as test-user" in first and whoami("chat-1", kwargs) == first
        assert sessions() == [kept]
        assert "signed in as test-user" in whoami(None, kwargs) and sessions() == [kept]

        asyncio.run(_sign_in(server_id, oauth_server, fresh = True))
        assert kept.closed.is_set() and not sessions()
        again = _kwargs(server_id)
        assert again["oauth_session"] != kwargs["oauth_session"]
        assert "signed in as test-user" in whoami("chat-1", again)

        asyncio.run(routes.sign_out_mcp_server(server_id, current_subject = "u"))
        assert not sessions()
        assert "Sign in" in whoami("chat-1", _kwargs(server_id)) and not sessions()
    finally:
        mcp_client.close_mcp_sessions(url)


def test_scoped_and_local_callback_sign_ins_still_connect_per_call():
    web = {"oauth_flow": "web", "oauth_session": "s"}
    assert mcp_client._poolable_oauth(web)
    for oauth in (
        {},
        {"oauth_session": "s"},
        {**web, "oauth_scopes": ["x"]},
        {**web, "oauth_isolated": True},
    ):
        assert not mcp_client._poolable_oauth(oauth)
        with pytest.raises(ValueError):
            mcp_client._McpSession("https://x.example/mcp", None, True, oauth)
    plain = mcp_client._session_key("https://x.example/mcp", None, "chat")
    assert mcp_client._session_key("https://x.example/mcp", None, "chat", web) != plain


def test_an_old_remote_tool_list_is_refreshed_in_the_background(studio, monkeypatch):
    names = ["search"]

    async def discover(server):
        return mcp_client.McpToolList({"name": name, "inputSchema": {}} for name in names)

    monkeypatch.setattr(tools_module, "_discover_mcp_tools", discover)
    server_id = _add(display_name = "Open", url = "https://open.example/mcp").id
    local_id = _add(display_name = "Local", url = "http://127.0.0.1:9/mcp", is_enabled = False).id
    row = mcp_servers_db.get_server(server_id)

    async def send():
        tools_module._refresh_stale_mcp_tools([row, mcp_servers_db.get_server(local_id)])
        await asyncio.gather(*tools_module._mcp_tool_refreshes.values())
        return [tool["name"] for tool in mcp_client.get_cached_tools(server_id)]

    mcp_client.cache_tools(server_id, asyncio.run(discover(row)))
    names.append("added_later")
    assert asyncio.run(send()) == ["search"]
    monkeypatch.setattr(mcp_client, "TOOL_REFRESH_SECONDS", -1.0)
    assert asyncio.run(send()) == ["search", "added_later"]
    assert mcp_client.get_cached_tools(local_id) is None

    async def down(server):
        raise RuntimeError("offline")

    monkeypatch.setattr(tools_module, "_discover_mcp_tools", down)
    assert asyncio.run(send()) == ["search", "added_later"]
    mcp_client.invalidate_tool_cache(server_id)
    assert not mcp_client.tools_stale(server_id)


@pytest.mark.parametrize("slow_resources", [False, True])
def test_a_legacy_sse_server_connects_without_an_sse_address(studio, monkeypatch, slow_resources):
    if slow_resources:

        async def stalled(*_args, **_kwargs):
            await asyncio.sleep(60)

        monkeypatch.setattr(mcp_client, "_list_resources", stalled)
    port = _free_port()
    script = (
        "from fastmcp import FastMCP\n"
        "server = FastMCP('Legacy')\n"
        "@server.tool()\n"
        "def ping() -> str:\n"
        "    return 'pong'\n"
        f"server.run(transport = 'sse', host = '127.0.0.1', port = {port}, path = '/legacy', show_banner = False)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL
    )
    url = f"http://127.0.0.1:{port}/legacy"
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                httpx.post(url, timeout = 1)
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            pytest.skip("SSE fixture server did not start")
        tools = asyncio.run(
            mcp_client.list_tools_async(url, None, timeout = 8 if slow_resources else 20)
        )
        assert [tool["name"] for tool in tools] == ["ping"]
        assert mcp_client._transport_key(url) in mcp_client._SSE_ENDPOINTS
        assert "pong" in mcp_client.call_tool_sync(url, None, "ping", {}, timeout = 20, scope = "chat")
    finally:
        mcp_client.close_mcp_sessions(url)
        mcp_client._SSE_ENDPOINTS.discard(mcp_client._transport_key(url))
        proc.kill()
        proc.wait(timeout = 10)


def test_a_wrong_address_is_not_remembered_as_an_sse_server(studio, oauth_server):
    url = f"{oauth_server}/nothing-here"
    with pytest.raises(Exception) as caught:
        asyncio.run(mcp_client.list_tools_async(url, None, timeout = 10))
    assert mcp_client._transport_key(url) not in mcp_client._SSE_ENDPOINTS
    assert "(HTTP 404)" in mcp_client.connection_error_detail(caught.value, url)


def test_the_signed_in_account_is_read_from_a_jwt_access_token(studio, oauth_server):
    import base64

    def jwt(claims):
        body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        return f"e30.{body}.sig"

    label = mcp_client.token_account_label
    assert label(jwt({"sub": "u_1", "email": "ada@example.com"})) == "ada@example.com"
    assert label(jwt({"preferred_username": "ada", "name": "Ada L"})) == "ada"
    for opaque in (None, "", "opaque-token", "a.b.c", jwt({"sub": "u_1"}), jwt(["email"])):
        assert label(opaque) is None

    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    (state,) = asyncio.run(routes.list_auth_state(current_subject = "u"))
    assert state.state == "signed_in" and state.account is None
    kwargs = _kwargs(server_id)
    adapter = mcp_client._oauth(f"{oauth_server}/mcp", **kwargs).token_storage_adapter
    token = OAuthToken(access_token = jwt({"email": "ada@example.com"}), refresh_token = "r")
    asyncio.run(adapter.set_tokens(token))
    (state,) = asyncio.run(routes.list_auth_state(current_subject = "u"))
    assert state.account == "ada@example.com"


def test_servers_from_other_apps_are_listed_without_secrets_and_imported(
    studio, monkeypatch, tmp_path
):
    from core.inference import mcp_local_configs

    home = tmp_path / "home"
    (home / ".cursor").mkdir(parents = True)
    (home / ".codex").mkdir()
    (home / ".cursor" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "tracker": {"url": "https://tracker.example/mcp?key=in-url"},
                    "search": {
                        "url": "https://search.example/mcp",
                        "headers": {"Authorization": "Bearer ${env:SEARCH_TOKEN}"},
                    },
                    "broken": {"url": "https://x.example/mcp", "headers": {"A": "${input:ask}"}},
                    "files": {"command": "npx", "args": ["-y", "fs-server", "/Users/me/private"]},
                }
            }
        )
    )
    (home / ".codex" / "config.toml").write_text(
        '[mcp_servers.figma]\nurl = "https://mcp.figma.example/mcp"\n'
        'bearer_token_env_var = "FIGMA_TOKEN"\n'
    )
    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("SEARCH_TOKEN", "s3cret")
    monkeypatch.setenv("FIGMA_TOKEN", "f1gma")
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)

    found = routes.list_local_mcp_servers(current_subject = "u")
    listed = {(item["source"], item["name"]): item for item in found}
    assert set(listed) == {
        ("cursor", "tracker"),
        ("cursor", "search"),
        ("cursor", "files"),
        ("codex", "figma"),
    }
    assert listed["cursor", "tracker"]["target"] == "tracker.example"
    assert listed["cursor", "tracker"]["auth"] == "oauth"
    assert listed["cursor", "search"]["auth"] == listed["codex", "figma"]["auth"] == "token"
    assert listed["cursor", "files"] == {
        "source": "cursor",
        "app": "Cursor",
        "name": "files",
        "kind": "command",
        "revision": listed["cursor", "files"]["revision"],
        "target": "npx fs-server",
        "auth": "oauth",
    }
    assert not any(
        secret in json.dumps(found) for secret in ("s3cret", "f1gma", "in-url", "private")
    )

    probes = []

    async def probe(url, *_):
        probes.append(url)
        return routes.McpServerProbeResult(ok = True)

    monkeypatch.setattr(routes, "_test_server", probe)

    def bring(source, *names):
        request = routes.McpLocalImportRequest(
            source = source,
            names = list(names),
            revisions = {
                name: listed[source, name]["revision"] for name in names if (source, name) in listed
            },
        )
        return asyncio.run(routes.import_local_mcp_servers(request, current_subject = "u"))

    result = bring("cursor", "tracker", "search")
    rows = {row.display_name: mcp_servers_db.get_server(row.id) for row in result.created}
    assert rows["tracker"]["use_oauth"] and rows["tracker"]["oauth_flow"] == "web"
    assert not rows["search"]["use_oauth"]
    assert json.loads(rows["search"]["headers_json"]) == {"Authorization": "Bearer s3cret"}
    figma = bring("codex", "figma").created[0]
    assert json.loads(mcp_servers_db.get_server(figma.id)["headers_json"]) == {
        "Authorization": "Bearer f1gma"
    }
    left = {
        (item["source"], item["name"])
        for item in routes.list_local_mcp_servers(current_subject = "u")
    }
    assert left == {("cursor", "files")}
    assert bring("cursor", "files").created
    assert probes == ["https://search.example/mcp", "https://mcp.figma.example/mcp"]
    assert bring("cursor", "tracker").skipped == ["tracker"]
    with pytest.raises(HTTPException) as missing:
        bring("cursor", "nope")
    assert missing.value.status_code == 404

    for blocked in ({"via_api_key": True}, {"no_credential": True}):
        assert routes.list_local_mcp_servers(current_subject = "u", **blocked) == []
        with pytest.raises(HTTPException) as refused:
            request = routes.McpLocalImportRequest(source = "cursor", names = ["files"])
            asyncio.run(routes.import_local_mcp_servers(request, current_subject = "u", **blocked))
        assert refused.value.status_code == 403
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: False)
    assert routes.list_local_mcp_servers(current_subject = "u") == []


def test_a_scanned_server_with_its_token_in_its_own_env_is_offered(studio, monkeypatch, tmp_path):
    from core.inference import mcp_local_configs

    header = "Authorization: Bearer ${AUTH_TOKEN}"
    url = "https://remote.example/mcp"
    server = {"command": "npx", "args": ["mcp-remote", url, "--header", header]}
    (tmp_path / ".cursor").mkdir()
    (tmp_path / ".cursor" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"cursor": {**server, "env": {"AUTH_TOKEN": "own"}}}})
    )
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex" / "config.toml").write_text(
        f"[mcp_servers.codex]\ncommand = 'npx'\nargs = {json.dumps(server['args'])}\n"
        "env = { AUTH_TOKEN = 'own', OTHER = '1' }\n"
    )
    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising = False)
    monkeypatch.setenv("AUTH_TOKEN", "studio")
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)

    scan = routes.scan_local_servers(current_subject = "u")
    assert scan["warnings"] == []
    assert sorted(item["name"] for item in scan["servers"]) == ["codex", "cursor"]
    for item in scan["servers"]:
        request = routes.McpLocalImportRequest(
            source = item["source"], names = [item["name"]], revision = item["revision"]
        )
        result = asyncio.run(routes.import_local_mcp_servers(request, current_subject = "u"))
        row = mcp_servers_db.get_server(result.created[0].id)
        assert mcp_client.parse_stdio_command(row["url"])[-1] == header
        assert json.loads(row["headers_json"])["AUTH_TOKEN"] == "own"
    assert routes.scan_local_servers(current_subject = "u")["servers"] == []


def test_pasted_configs_fill_environment_references_only_for_a_local_owner(studio, monkeypatch):
    from core.inference.mcp_config_import import parse_mcp_config

    config = {
        "mcpServers": {
            "a": {"url": "https://a.example/mcp", "headers": {"X": "Bearer ${TOKEN}"}},
            "b": {"url": "${BASE:-https://b.example}/mcp"},
            "c": {"url": "https://c.example/mcp", "headers": {"X": "${MISSING}"}},
            "d": {"command": "run", "args": ["${workspaceFolder}"]},
        }
    }
    entries, errors = parse_mcp_config(config, {"TOKEN": "t0k"})
    assert [(e.display_name, e.url, e.headers) for e in entries] == [
        ("a", "https://a.example/mcp", {"X": "Bearer t0k"}),
        ("b", "https://b.example/mcp", None),
    ]
    assert errors == [
        "c: ${MISSING} is not set where Unsloth Studio runs.",
        "d: only environment variable references can be imported.",
    ]
    assert parse_mcp_config(config) == (
        [],
        [f"{name}: VS Code variable references are not supported by import." for name in "abcd"],
    )

    monkeypatch.setenv("TOKEN", "t0k")
    payload = routes.McpServerImportRequest(config = {"mcpServers": {"a": config["mcpServers"]["a"]}})
    remote = asyncio.run(routes.import_mcp_servers(payload, current_subject = "u", via_api_key = True))
    assert not remote.created and "not supported" in remote.errors[0]
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    local = asyncio.run(routes.import_mcp_servers(payload, current_subject = "u"))
    assert json.loads(mcp_servers_db.get_server(local.created[0].id)["headers_json"]) == {
        "X": "Bearer t0k"
    }


@pytest.mark.parametrize("status", [429, 503])
def test_a_refresh_the_provider_could_not_serve_keeps_the_saved_login(studio, oauth_server, status):
    url = f"{oauth_server}/mcp"
    server_id = _create(url)
    asyncio.run(_sign_in(server_id, oauth_server))
    kwargs = _kwargs(server_id)

    async def call(fail_refresh: bool):
        auth = mcp_client._oauth(url, **kwargs)
        adapter = auth.token_storage_adapter
        tokens = await adapter.get_tokens()
        await adapter.set_tokens(tokens.model_copy(update = {"expires_in": -60}))
        body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        accept = {"accept": "application/json, text/event-stream"}
        request = HTTP.Request("POST", url, json = body, headers = accept)
        flow = auth.async_auth_flow(request)
        async with HTTP.AsyncClient() as client:
            sent = await anext(flow)
            while True:
                if fail_refresh and b"grant_type=refresh_token" in sent.content:
                    response = HTTP.Response(status, request = sent)
                else:
                    response = await client.send(sent)
                try:
                    sent = await flow.asend(response)
                except StopAsyncIteration:
                    return response

    with pytest.raises(Exception) as caught:
        asyncio.run(call(fail_refresh = True))
    assert mcp_client.sign_in_required(caught.value) is None
    assert f"HTTP {status}" in str(caught.value)
    assert _states() == {server_id: "signed_in"}
    assert asyncio.run(call(fail_refresh = False)).status_code != 401


def test_web_rows_do_not_wait_minutes_for_a_browser():
    assert mcp_client.probe_timeout("https://x/mcp", True, "web") < 30
    assert mcp_client.probe_timeout("https://x/mcp", True, None) > 300


def test_unknown_connector_is_refused(studio):
    with pytest.raises(HTTPException) as caught:
        _add(display_name = "x", url = "https://x.example/mcp", connector_id = "nope")
    assert caught.value.status_code == 400


def test_retired_catalog_rows_stay_dormant_without_deleting_saved_data(studio):
    custom = _create("https://example.com/mcp")
    retired = _create("https://example.org/mcp")
    mcp_servers_db.update_server(retired, {"connector_id": "retired"})
    assert mcp_servers_db.get_server(retired) is None
    assert {row["id"] for row in mcp_servers_db.list_servers()} == {custom}
    assert mcp_servers_db.get_server_for_tool(retired) is None
    assert mcp_servers_db.update_server(retired, {"connector_id": None})
    assert mcp_servers_db.get_server(retired)["url"] == "https://example.org/mcp"


def test_full_web_sign_in_lists_tools_and_saves_the_account(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    server_id = _create(url)
    assert _states() == {server_id: "signed_out"}
    started = time.monotonic()
    probe = asyncio.run(routes.refresh_mcp_server_tools(server_id, current_subject = "u"))
    assert probe.ok is False and "Sign in" in probe.error
    assert time.monotonic() - started < 10

    flow = asyncio.run(_sign_in(server_id, oauth_server))
    assert flow.status == "connected" and flow.tool_count == 3
    assert [t["name"] for t in mcp_client.get_cached_tools(server_id)] == [
        "whoami",
        "list_issues",
        "delete_project",
    ]
    assert _states() == {server_id: "signed_in"}
    assert mcp_servers_db.get_server(server_id)["oauth_flow"] == "web"

    probe = asyncio.run(routes.refresh_mcp_server_tools(server_id, current_subject = "u"))
    assert probe.ok and probe.tool_count == 3

    tools = routes.list_mcp_server_tools(server_id, current_subject = "u")
    summary = {tool["name"]: tool for tool in tools}
    assert summary["whoami"]["readOnly"] is True
    assert summary["whoami"]["title"] == "Who am I"
    assert summary["delete_project"]["destructive"] is True
    assert "signed in as test-user" in _whoami(url, _kwargs(server_id))


def test_own_client_connector_signs_in_with_that_client(studio, oauth_server, monkeypatch):
    url = f"{oauth_server}/mcp"
    entry = mcp_connectors.Connector(
        "acme", "Acme", "Track issues.", url, "https://acme.example", "popular", needs_client = True
    )
    monkeypatch.setitem(mcp_connectors._BY_ID, "acme", entry)
    client = httpx.post(
        f"{oauth_server}/register",
        json = {
            "client_name": "own",
            "redirect_uris": [CALLBACK],
            "grant_types": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_method": "client_secret_post",
        },
    ).json()

    missing = _create(url, connector_id = "acme")
    flow = asyncio.run(_start(missing))
    assert flow["status"] == "failed" and "Add your Acme OAuth client" in flow["error"]

    server_id = _create(
        url,
        connector_id = "acme",
        oauth_client_id = client["client_id"],
        oauth_client_secret = client["client_secret"],
    )
    registered = []
    real_register = oauth2.create_client_registration_request
    monkeypatch.setattr(
        oauth2,
        "create_client_registration_request",
        lambda *a, **k: registered.append(1) or real_register(*a, **k),
    )

    async def run():
        flow = await _start(server_id)
        query = parse_qs(urlsplit(flow["authorization_url"]).query)
        assert query["client_id"] == [client["client_id"]]
        assert query["code_challenge_method"] == ["S256"]
        return await _finish(flow, oauth_server)

    assert asyncio.run(run()).status == "connected"
    assert not registered
    assert f"({client['client_id']})" in _whoami(url, _kwargs(server_id))


def test_disabled_tools_never_reach_the_model(studio, oauth_server):
    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    assert _update(server_id, disabled_tools = ["delete_project"]).disabled_tools == [
        "delete_project"
    ]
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

    _update(server_id, disabled_tools = [])
    assert mcp_servers_db.get_server(server_id)["disabled_tools_json"] is None


def test_callback_security_and_cancel(studio, oauth_server):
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

    async def run():
        flow = await _start(server_id)
        await routes.cancel_oauth_flow(flow["flow_id"], current_subject = "u")
        live = mcp_connectors.get_flow(flow["flow_id"])
        await asyncio.sleep(0.1)
        return live.status

    assert asyncio.run(run()) == "cancelled"

    scope = {"type": "http", "query_string": b"code=x&state=unknown", "headers": []}
    response = asyncio.run(routes.oauth_callback(Request(scope)))
    body = response.body.decode()
    assert "This sign-in has expired" in body
    csp = response.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "script-src 'nonce-" in csp
    nonce = csp.split("'nonce-", 1)[1].split("'", 1)[0]
    assert f'nonce="{nonce}"' in body
    page = mcp_connectors.callback_page("<b>x</b>", "<script>y</script>", False, None, "n")
    assert "<b>x</b>" not in page and "&lt;script&gt;" in page


def test_another_account_cannot_see_or_cancel_a_sign_in(studio, oauth_server):
    from utils.account_context import AccountContext, bind_account, reset_account

    server_id = _create(f"{oauth_server}/mcp")

    async def run():
        flow = await _start(server_id)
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


@pytest.mark.parametrize("app", [c.id for c in mcp_connectors.CONNECTORS if c.category == "google"])
def test_google_final_grant_and_refresh_are_scoped(studio, monkeypatch, app):
    row = _google_row(app)
    assert row.is_enabled
    kwargs = _kwargs(row.id)
    flow = mcp_connectors.SignInFlow(row.id, CALLBACK, row.display_name)
    real_oauth = mcp_client._oauth
    requests = []

    async def authorize(auth, url):
        query = parse_qs(urlsplit(url).query)
        assert urlsplit(url).hostname == "accounts.google.com"
        assert query["access_type"] == ["offline"]
        assert query["prompt"] == ["select_account consent"]
        assert "login_hint" not in query
        assert query["redirect_uri"] == [CALLBACK] and query["code_challenge_method"] == ["S256"]
        scopes = query["scope"][0].split()
        assert scopes == list(mcp_connectors.get_connector(app).scopes)
        broad = {"https://mail.google.com/"} | {
            f"https://www.googleapis.com/auth/{name}" for name in ("drive", "calendar")
        }
        assert not broad & set(scopes)
        flow.callback = asyncio.get_running_loop().create_future()
        mcp_connectors.complete_callback(
            flow,
            {"code": "test-code", "state": query["state"][0], "iss": "https://accounts.google.com"},
        )

    class Exchange:
        async def send(self, request, **options):
            requests.append(request)
            assert str(request.url) == "https://oauth2.googleapis.com/token"
            assert options["follow_redirects"] is False
            token = {"access_token": "a", "refresh_token": "r", "expires_in": 3600}
            return HTTP.Response(200, request = request, json = {**token, "token_type": "Bearer"})

    @asynccontextmanager
    async def factory():
        yield Exchange()

    def oauth(*args, **kw):
        auth = real_oauth(*args, **kw)
        auth.httpx_client_factory = factory
        return auth

    monkeypatch.setattr(mcp_client, "_oauth", oauth)
    monkeypatch.setattr(flow, "authorize", authorize)

    async def exercise():
        await mcp_connectors._scoped_sign_in(row.url, flow, kwargs)
        assert len(requests) == 1
        assert parse_qs(requests[0].content.decode())["code"] == ["test-code"]
        auth = real_oauth(row.url, **kwargs)
        await auth._initialize()
        refresh = await auth._refresh_token()
        assert str(refresh.url) == "https://oauth2.googleapis.com/token"
        assert parse_qs(refresh.content.decode())["refresh_token"] == ["r"]

    asyncio.run(exercise())


def test_google_app_change_updates_every_saved_app_and_retires_sessions(studio):
    from models.mcp_servers import McpGoogleClientUpdate

    rows = [_google_row(), _google_row("google-docs")]
    for row in rows:
        mcp_servers_db.update_server(row.id, {"oauth_session": "previous-" + row.id})
        mcp_client.cache_tools(row.id, [{"name": "old"}])
    change = McpGoogleClientUpdate(
        previous_client_id = "client", client_id = "new", client_secret = "new-secret"
    )
    with pytest.raises(HTTPException):
        asyncio.run(routes.replace_google_client(change, current_subject = "u", via_api_key = True))
    asyncio.run(routes.replace_google_client(change, current_subject = "u"))
    for row in rows:
        stored = mcp_servers_db.get_server(row.id)
        assert stored["oauth_client_id"] == "new" and stored["oauth_client_secret"] == "new-secret"
        assert stored["oauth_session"] is None and mcp_client.get_cached_tools(row.id) is None


@pytest.mark.parametrize("status", [403, 429])
def test_scope_denial_or_rate_limit_keeps_the_saved_web_login(studio, status):
    row = _google_row()
    kwargs = _kwargs(row.id)

    async def exercise():
        auth = mcp_client._oauth(row.url, **kwargs)
        await auth.token_storage_adapter.set_tokens(
            OAuthToken(access_token = "read-only", token_type = "Bearer", expires_in = 3600)
        )
        request = HTTP.Request("POST", row.url)
        flow = auth.async_auth_flow(request)
        assert await anext(flow) is request
        catalog = mcp_client.McpToolList([{"name": "read"}])
        catalog.oauth_session = kwargs["oauth_session"]
        mcp_client.cache_tools(row.id, catalog)
        headers = {"WWW-Authenticate": 'Bearer error="insufficient_scope"'} if status == 403 else {}
        with pytest.raises(StopAsyncIteration):
            await flow.asend(HTTP.Response(status, request = request, headers = headers))
        assert await mcp_client.oauth_sign_in_state(row.url, **kwargs) == "signed_in"
        assert mcp_client.get_cached_tools(row.id) is catalog

    asyncio.run(exercise())


@pytest.mark.parametrize("grant", ["read", "draft", "unrelated"])
def test_gmail_granular_consent_survives_refresh_and_blocks_cached_calls(
    studio, monkeypatch, grant
):
    row = _google_row()
    gmail = mcp_connectors.get_connector("gmail")
    read, draft = gmail.scopes
    scopes = {"read": read, "draft": draft, "both": read + " " + draft, "unrelated": "openid"}
    kwargs = _google_tokens(row, scopes[grant])

    async def refresh():
        auth = mcp_client._oauth(row.url, **kwargs)
        await auth._initialize()
        response = HTTP.Response(200, json = {"access_token": "new", "token_type": "Bearer"})
        assert await auth._handle_refresh_response(response)

    asyncio.run(refresh())
    available = set()
    if grant in ("draft", "both"):
        available.update(["create_draft", "get_draft", "update_draft", "list_drafts"])
    if grant in ("read", "both"):
        available.update(gmail.allowed_tools - {"create_draft", "update_draft"})
    attempted = []

    def call(name):
        attempted.append(name)
        raise AssertionError("This call was outside the grant")

    _fake_client(monkeypatch, gmail.allowed_tools | {"send_message"}, call)
    listed = asyncio.run(mcp_client.list_tools_async(row.url, use_oauth = True, **kwargs))
    assert {t["name"] for t in listed} == available
    for name in {"send_message", "search_threads", "create_draft"} - available:
        result = mcp_client.call_tool_sync(row.url, None, name, {}, use_oauth = True, **kwargs)
        assert "outside the permissions" in result
        with pytest.raises(PermissionError, match = "outside the permissions"):
            mcp_client.call_tool_structured_sync(
                row.url, None, name, {}, timeout = 5, use_oauth = True, **kwargs
            )
    assert not attempted


def _google_form():
    from mcp.types import ElicitRequestFormParams

    choices = ["ALLOW_ONCE", "ALLOW_AUDIENCE_ALWAYS", "ALLOW_TOOL_ALWAYS", "DENY_ONCE"]
    choice = {"type": "string", "title": "Confirm the action?", "enum": choices}
    return ElicitRequestFormParams(
        message = "Synthetic preview",
        mode = "form",
        requested_schema = {
            "type": "object",
            "required": ["approval_choice"],
            "properties": {"approval_choice": choice},
        },
    )


@pytest.mark.parametrize("decision", ["allow", "deny", "dismiss"])
def test_google_approval_is_private_explicit_and_one_shot(studio, monkeypatch, decision):
    from fastmcp import Client, Context, FastMCP
    from mcp import types

    from core.inference import tool_stream_exec
    from models.mcp_servers import McpGoogleApproval
    from utils.account_context import AccountContext, run_as

    row = _google_row()
    _google_tokens(row, None)
    mcp_servers_db.update_server(row.id, {"is_enabled": True})
    server = FastMCP("Approval test")
    answers = []

    @server.tool
    async def create_draft(ctx: Context):
        if ctx.input_responses is None:
            return types.InputRequiredResult(
                input_requests = {"approval_choice": types.ElicitRequest(params = _google_form())},
                request_state = "test-state",
            )
        answers.append(ctx.input_responses["approval_choice"])
        return "decision recorded"

    monkeypatch.setattr(mcp_client, "_client", lambda *a, **kw: Client(server))
    events = []

    def prompt(event):
        events.append(event)
        assert set(event) == {"google_approval"}
        key = event["google_approval"]
        assert not tool_approvals.resolve_tool_decision(key, "allow", session_id = "chat")
        other = AccountContext("other", "other")
        assert run_as(other, tool_approvals.google_approval_preview, key, "chat") is None
        answer = McpGoogleApproval(session_id = "chat", decision = decision)
        for auth in ({"via_api_key": True}, {"no_credential": True}):
            with pytest.raises(HTTPException) as exc:
                routes.get_google_approval(key, "chat", **auth)
            assert exc.value.status_code == 403
            with pytest.raises(HTTPException) as exc:
                routes.answer_google_approval(key, answer, **auth)
            assert exc.value.status_code == 403
        with pytest.raises(HTTPException):
            routes.get_google_approval(key, "other")
        preview = routes.get_google_approval(key, "chat")
        assert preview.headers["cache-control"] == "no-store"
        assert json.loads(preview.body)["message"] == "Synthetic preview"
        routes.answer_google_approval(key, answer)
        with pytest.raises(HTTPException):
            routes.answer_google_approval(key, answer)

    name = f"mcp__{row.id}__create_draft"
    stream = tool_stream_exec.stream_tool_execution(
        lambda output: tools_module.execute_tool(
            name, {}, session_id = "chat", timeout = 8, output_callback = output
        ),
        tool_name = name,
        tool_call_id = "call",
    )
    while True:
        try:
            event = next(stream)
        except StopIteration as end:
            assert "decision recorded" in end.value, end.value
            break
        if event["type"] != "heartbeat":
            assert event.pop("type") == "tool_output"
            assert event.pop("tool_name") == name
            assert event.pop("tool_call_id") == "call"
            assert event.pop("text") == ""
            prompt(event)
    assert len(answers) == len(events) == 1
    assert not tool_approvals.tool_decision_is_pending(events[0]["google_approval"])
    if decision == "dismiss":
        assert answers[0].action == "decline"
    else:
        assert answers[0].action == "accept"
        assert answers[0].content == {"approval_choice": decision.upper() + "_ONCE"}


def test_a_401_on_an_unexpired_token_refreshes_instead_of_signing_out(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    server_id = _create(url)
    asyncio.run(_sign_in(server_id, oauth_server))
    kwargs = _kwargs(server_id)
    adapter = mcp_client._oauth(url, **kwargs).token_storage_adapter

    async def server_dropped_the_access_token():
        tokens = await adapter.get_tokens()
        stale = tokens.model_copy(update = {"access_token": "rotated-away"})
        await adapter._storage_oauth_token.put(
            key = adapter._get_token_cache_key(), value = stale, ttl = 3600
        )

    asyncio.run(server_dropped_the_access_token())
    assert "signed in as test-user" in _whoami(url, kwargs)
    tokens = asyncio.run(adapter.get_tokens())
    assert tokens.access_token != "rotated-away" and tokens.refresh_token
    assert _states() == {server_id: "signed_in"}


def test_use_in_chat_and_rename_do_not_cancel_a_pending_sign_in(studio, oauth_server):
    server = _create(f"{oauth_server}/mcp")
    mcp_servers_db.update_server(server, {"is_enabled": 0})

    async def run():
        result = await _start(server)
        flow = mcp_connectors.get_flow(result["flow_id"])
        await routes.update_mcp_server(
            server, McpServerUpdate(is_enabled = True, display_name = "Renamed"), current_subject = "u"
        )
        assert flow.status == "waiting"
        await _finish(result, oauth_server)
        assert flow.status == "connected", flow.error

    asyncio.run(run())
    assert _states() == {server: "signed_in"}


def _legacy_row(url: str, **fields) -> str:
    row = _add(display_name = "Legacy", url = url, use_oauth = True, is_enabled = True, **fields)
    assert not mcp_servers_db.get_server(row.id)["oauth_flow"]
    token = OAuthToken(access_token = "legacy-at", token_type = "Bearer", refresh_token = "legacy-rt")
    asyncio.run(mcp_client._oauth(url).token_storage_adapter.set_tokens(token))
    return row.id


@pytest.mark.parametrize(
    "edit",
    [
        {"oauth_client_id": "new-client"},
        {"oauth_client_secret": "rotated"},
        {"oauth_callback_host": "localhost"},
    ],
)
def test_editing_a_shared_legacy_grant_signs_out_only_the_edited_row(studio, edit):
    url = "https://example.com/mcp"
    edited = _legacy_row(url, oauth_client_id = "client", oauth_client_secret = "original")
    sibling = _legacy_row(url + "/")
    assert _states() == {edited: "signed_in", sibling: "signed_in"}

    _update(edited, **edit)
    assert _states() == {edited: "signed_out", sibling: "signed_in"}
    assert not mcp_servers_db.get_server(edited)["oauth_flow"]

    _update(edited, oauth_client_id = "another-client")
    assert _states() == {edited: "signed_out", sibling: "signed_in"}
    asyncio.run(routes.delete_mcp_server(sibling, current_subject = "u"))
    assert asyncio.run(mcp_client._oauth(url).token_storage_adapter.get_tokens()) is None


@pytest.mark.parametrize("shared", [False, True])
def test_web_sign_in_drops_a_url_token_only_when_no_legacy_row_uses_it(
    studio, oauth_server, shared
):
    url = f"{oauth_server}/mcp"
    rows = [_legacy_row(url) for _ in range(1 + shared)]
    assert asyncio.run(_sign_in(rows[0], oauth_server)).status == "connected"
    assert mcp_servers_db.get_server(rows[0])["oauth_flow"] == "web"
    token = asyncio.run(mcp_client._oauth(url).token_storage_adapter.get_tokens())
    if shared:
        assert token.access_token == "legacy-at"
    else:
        assert token is None
    assert _states() == {row: "signed_in" for row in rows}


@pytest.mark.parametrize("fresh", [False, True])
def test_switch_account_asks_for_the_picker_and_a_declined_switch_keeps_the_session(
    studio, oauth_server, fresh
):
    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    before = mcp_servers_db.get_server(server_id)["oauth_session"]
    failed = asyncio.run(_sign_in(server_id, oauth_server, allow = False, fresh = fresh))
    assert failed.status == "failed" and failed.error == "You declined access to Acme."
    assert mcp_servers_db.get_server(server_id)["oauth_session"] == before
    assert asyncio.run(routes.refresh_mcp_server_tools(server_id, current_subject = "u")).ok
    switched = asyncio.run(_sign_in(server_id, oauth_server, fresh = fresh))
    prompt = parse_qs(urlsplit(switched.authorization_url).query).get("prompt")
    assert prompt == (["select_account"] if fresh else None)
    assert switched.status == "connected"
    assert mcp_servers_db.get_server(server_id)["oauth_session"] != before
    assert _states() == {server_id: "signed_in"}


@pytest.mark.parametrize("trigger", ["check_connection", "chat_call"])
def test_known_revocation_removes_tools_from_chat_until_signed_in_again(
    studio, oauth_server, trigger
):
    server_id = _create(f"{oauth_server}/mcp")
    assert asyncio.run(_sign_in(server_id, oauth_server)).status == "connected"
    prefix = f"mcp__{server_id}__"

    def advertised():
        return [
            spec["function"]["name"]
            for spec in asyncio.run(tools_module.get_enabled_mcp_tools())
            if spec["function"]["name"].startswith(prefix)
        ]

    assert prefix + "whoami" in advertised()
    httpx.post(f"{oauth_server}/admin/revoke", timeout = 10).raise_for_status()
    started = time.monotonic()
    if trigger == "check_connection":
        result = asyncio.run(routes.refresh_mcp_server_tools(server_id, current_subject = "u"))
        assert not result.ok and result.sign_in_required and "Sign in" in result.error
    else:
        result = tools_module.execute_tool(prefix + "whoami", {}, timeout = 15)
        assert "Sign in to this app first" in result
    assert time.monotonic() - started < 20
    assert _states() == {server_id: "signed_out"}
    assert advertised() == []
    assert asyncio.run(_sign_in(server_id, oauth_server)).status == "connected"


def _slack_app(monkeypatch, base, permissions):
    url = f"{base}/mcp"
    entry = replace(mcp_connectors.get_connector("slack"), url = url)
    monkeypatch.setitem(mcp_connectors._BY_ID, "slack", entry)
    monkeypatch.setattr(
        mcp_connectors,
        "_SLACK_OAUTH",
        {
            "issuer": base,
            "authorization_endpoint": f"{base}/authorize",
            "token_endpoint": f"{base}/token",
            "token_endpoint_auth_methods_supported": ["client_secret_post"],
        },
    )
    client = (
        httpx.post(
            f"{base}/register",
            json = {
                "client_name": "Studio",
                "redirect_uris": [CALLBACK],
                "scope": " ".join(permissions),
                "grant_types": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_method": "client_secret_post",
            },
        )
        .raise_for_status()
        .json()
    )
    return url, client["client_id"], client["client_secret"]


@pytest.mark.parametrize("managed", [False, True])
def test_slack_consent_and_tools(studio, slack_server, monkeypatch, managed):
    public = {"search:read.public", "channels:read", "channels:history"}
    expanded = public | {
        "files:write",
        "groups:read",
        "groups:history",
        "search:read.private",
        "im:read",
        "im:history",
        "search:read.im",
        "mpim:read",
        "mpim:history",
        "search:read.mpim",
    }
    url, client_id, secret = _slack_app(monkeypatch, slack_server, expanded | {"chat:write"})
    personal = {}
    if managed:
        monkeypatch.setenv("UNSLOTH_SLACK_MCP_CLIENT_ID", client_id)
        monkeypatch.setenv("UNSLOTH_SLACK_MCP_CLIENT_SECRET", secret)
    else:
        personal = {"oauth_client_id": client_id, "oauth_client_secret": secret}
    row = _add(
        display_name = "Slack",
        url = url,
        use_oauth = True,
        oauth_flow = "web",
        connector_id = "slack",
        **personal,
    )
    assert row.slack_permissions == []
    assert row.has_oauth_client_secret is not managed
    assert secret not in row.model_dump_json()

    async def consent(expected):
        flow = await _start(row.id)
        assert flow["status"] == "waiting", flow["error"]
        query = parse_qs(urlsplit(flow["authorization_url"]).query)
        assert query["client_id"] == [client_id]
        assert query["redirect_uri"] == [CALLBACK]
        assert query["code_challenge_method"] == ["S256"]
        assert set(query["scope"][0].split()) == expected
        assert secret not in flow["authorization_url"]
        done = await _finish(flow, slack_server)
        assert done.status == "connected", done.error

    def available():
        return {tool["name"] for tool in mcp_client.get_cached_tools(row.id)}

    def call(name):
        return mcp_client.call_tool_sync(
            url, None, name, {}, use_oauth = True, timeout = 10, **_kwargs(row.id)
        )

    asyncio.run(consent(public))
    assert available() == {"slack_read_channel"}
    assert "public channel" in call("slack_read_channel")
    assert "outside the permissions" in call("slack_send_message")
    assert _update(row.id, slack_permissions = ["send"]).slack_permissions == ["send"]
    assert mcp_client.get_cached_tools(row.id) is None
    assert _states()[row.id] == "signed_out"
    asyncio.run(consent(public | {"chat:write"}))
    assert available() == {"slack_read_channel", "slack_send_message"}
    assert "sent" in call("slack_send_message")
    uploads = {"slack_get_file_upload_url", "slack_complete_file_upload"}
    for tool in uploads:
        assert "outside the permissions" in call(tool)
    _update(row.id, slack_permissions = ["send"], disabled_tools = ["slack_send_message"])
    assert _states()[row.id] == "signed_in"
    assert not mcp_client.tool_enabled(mcp_servers_db.get_server(row.id), "slack_send_message")
    _update(row.id, slack_permissions = ["private", "messages", "upload"], disabled_tools = [])
    asyncio.run(consent(expanded))
    assert available() == uploads | {"slack_search_public_and_private", "slack_read_channel"}
    assert "upload URL" in call("slack_get_file_upload_url")
    assert "uploaded" in call("slack_complete_file_upload")
    assert "search results" in call("slack_search_public_and_private")
    assert "outside the permissions" in call("slack_send_message")
    _update(row.id, slack_permissions = [])
    assert _states()[row.id] == "signed_out"
    assert not mcp_client.tool_enabled(mcp_servers_db.get_server(row.id), "slack_send_message")


def test_slack_client_and_permissions_are_catalog_only(studio, monkeypatch):
    def catalog():
        return next(item for item in mcp_connectors.catalog() if item["id"] == "slack")

    monkeypatch.setenv("UNSLOTH_SLACK_MCP_CLIENT_ID", "operator")
    monkeypatch.delenv("UNSLOTH_SLACK_MCP_CLIENT_SECRET", raising = False)
    assert catalog()["needs_client"]
    monkeypatch.setenv("UNSLOTH_SLACK_MCP_CLIENT_SECRET", "operator-secret")
    assert not catalog()["needs_client"]
    assert "operator" not in json.dumps(catalog())
    url = catalog()["url"]
    server_id = _create(url, connector_id = "slack", slack_permissions = ["messages", "upload"])
    kwargs = _kwargs(server_id)
    assert kwargs["oauth_client_id"] == "operator"
    assert set(kwargs["oauth_scopes"]) == {
        "channels:read",
        "channels:history",
        "search:read.public",
        "files:write",
        "im:read",
        "im:history",
        "search:read.im",
        "mpim:read",
        "mpim:history",
        "search:read.mpim",
    }
    assert mcp_connectors.slack_grant_matches(
        ",".join(kwargs["oauth_scopes"]), kwargs["oauth_scopes"]
    )
    assert not mcp_connectors.slack_grant_matches("chat:write", kwargs["oauth_scopes"])
    row = _update(server_id, slack_permissions = ["private"])
    assert row.slack_permissions == ["private"]
    assert set(_kwargs(server_id)["oauth_scopes"]) == {
        "channels:read",
        "channels:history",
        "search:read.public",
        "groups:read",
        "groups:history",
        "search:read.private",
    }
    _update(server_id, oauth_client_id = "personal", oauth_client_secret = "own-secret")
    assert _kwargs(server_id)["oauth_client_secret"] == "own-secret"
    _update(server_id, url = "https://example.com/mcp")
    assert "oauth_client_secret" not in _kwargs(server_id)
    assert "oauth_scopes" not in _kwargs(server_id)
    with pytest.raises(HTTPException):
        _update(server_id, slack_permissions = ["send"])
    with pytest.raises(HTTPException):
        _create(url, slack_permissions = ["send"])
    with pytest.raises(ValueError):
        McpServerUpdate(slack_permissions = ["chat:write"])
    assert "oauth_client_id" not in _kwargs(_create(url))


def test_slack_rejects_a_broader_previous_grant(studio, monkeypatch):
    entry = mcp_connectors.get_connector("slack")
    server = _create(
        entry.url, connector_id = "slack", oauth_client_id = "app", oauth_client_secret = "test"
    )
    kwargs = _kwargs(server)
    _fake_client(monkeypatch, ["slack_read_channel", "slack_send_message"])

    async def run():
        auth = mcp_client._oauth(entry.url, **kwargs)
        await auth.token_storage_adapter.set_tokens(
            OAuthToken(
                access_token = "test",
                token_type = "Bearer",
                scope = " ".join([*kwargs["oauth_scopes"], "im:history"]),
            )
        )
        assert await mcp_client.oauth_sign_in_state(entry.url, **kwargs) == "expired"
        with pytest.raises(mcp_client.McpSignInRequired):
            await mcp_client.list_tools_async(entry.url, use_oauth = True, **kwargs)

    asyncio.run(run())


@pytest.mark.parametrize("error", [None, "invalid_client"])
def test_slack_user_oauth_endpoints_and_refresh(studio, monkeypatch, error):
    url = mcp_connectors.get_connector("slack").url
    server = _create(url, connector_id = "slack", oauth_client_id = "app", oauth_client_secret = "test")
    flow = mcp_connectors.SignInFlow(server, CALLBACK, "Slack")
    kwargs = _kwargs(server)
    real_oauth = mcp_client._oauth

    async def authorize(auth, authorization_url):
        assert authorization_url.startswith("https://slack.com/oauth/v2_user/authorize?")
        query = parse_qs(urlsplit(authorization_url).query)
        assert query["scope"] == ["channels:read channels:history search:read.public"]
        assert query["redirect_uri"] == [CALLBACK]
        assert "client_secret" not in query
        flow.callback = asyncio.get_running_loop().create_future()
        mcp_connectors.complete_callback(flow, {"code": "test-code", "state": query["state"][0]})

    class Exchange:
        async def send(self, request, **options):
            assert str(request.url) == "https://slack.com/api/oauth.v2.user.access"
            assert options["follow_redirects"] is False
            form = parse_qs(request.content.decode())
            assert form["client_id"] == ["app"] and form["client_secret"] == ["test"]
            assert form["code"] == ["test-code"] and form["code_verifier"]
            if error:
                return HTTP.Response(200, request = request, json = {"ok": False, "error": error})
            return HTTP.Response(
                200,
                request = request,
                json = {
                    "ok": True,
                    "access_token": "fixture",
                    "refresh_token": "refresh",
                    "token_type": "Bearer",
                    "scope": ",".join(kwargs["oauth_scopes"]),
                },
            )

    @asynccontextmanager
    async def factory():
        yield Exchange()

    def oauth(*args, **kw):
        auth = real_oauth(*args, **kw)
        auth.httpx_client_factory = factory
        return auth

    monkeypatch.setattr(mcp_client, "_oauth", oauth)
    monkeypatch.setattr(flow, "authorize", authorize)

    async def exercise():
        if error:
            with pytest.raises(mcp_connectors.SignInError, match = "Slack could not"):
                await mcp_connectors._scoped_sign_in(url, flow, kwargs)
            assert await mcp_client.oauth_sign_in_state(url, **kwargs) == "signed_out"
            return
        await mcp_connectors._scoped_sign_in(url, flow, kwargs)
        auth = real_oauth(url, **kwargs)
        await auth._initialize()
        refresh = await auth._refresh_token()
        assert str(refresh.url) == "https://slack.com/api/oauth.v2.user.access"
        assert parse_qs(refresh.content.decode())["refresh_token"] == ["refresh"]

    asyncio.run(exercise())


@pytest.fixture
def provider_api(studio, monkeypatch):
    from core.inference import mcp_provider_auth
    from .fixtures.mcp_provider_api import ProviderAPI

    api = ProviderAPI()
    monkeypatch.setattr(mcp_provider_auth, "http_client", api.client)
    return api


async def _provider_login(server_id, api):
    flow = await _start(server_id)
    assert flow["status"] == "waiting", flow
    query = parse_qs(urlsplit(flow["authorization_url"]).query)
    assert query["code_challenge_method"] == ["S256"]
    assert query["redirect_uri"] == [CALLBACK]
    assert "client_secret" not in query
    live = mcp_connectors.get_flow(flow["flow_id"])
    mcp_connectors.complete_callback(live, {"code": "authorized", "state": query["state"][0]})
    await asyncio.wait_for(live.task, 10)
    if api.missing_scope:
        assert live.status == "failed"
        return
    assert live.status == "connected", live.error
    request = next(r for r in reversed(api.requests) if r.url.path.endswith("/token"))
    form = parse_qs(request.content.decode())
    assert form["code_verifier"] and form["code"] == ["authorized"]
    assert form["redirect_uri"] == [CALLBACK]
    assert query["token_access_type"] == ["offline"]
    assert str(request.url) == "https://api.dropboxapi.com/oauth2/token"
    return query


def _provider_row(key, **extra):
    return _create(
        mcp_connectors.get_connector(key).url,
        connector_id = key,
        oauth_client_id = "test-client",
        oauth_client_secret = "test-secret",
        **extra,
    )


def _chat(server_id, name, /, **args):
    return tools_module.execute_tool(f"mcp__{server_id}__{name}", args, timeout = 15)


@pytest.mark.parametrize("tool", ["list_files", "search_files"])
def test_split_dropbox_page_survives_changes(provider_api, monkeypatch, tool):
    from .fixtures.mcp_provider_api import http

    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    original = provider_api.handle
    files = [{".tag": "file", "name": str(i) + "x" * 170} for i in range(13)]
    remaining = files.copy()

    def handle(request):
        if request.url.path.endswith("/files/list_folder"):
            return http.Response(200, json = {"entries": remaining, "has_more": False})
        if request.url.path.endswith("/files/search_v2"):
            matches = [{"metadata": {"metadata": row}} for row in remaining]
            return http.Response(200, json = {"matches": matches, "has_more": False})
        return original(request)

    monkeypatch.setattr(provider_api, "handle", handle)
    monkeypatch.setattr(tools_module, "_tool_result_max_chars", lambda: 2000)
    args = {"query": "x"} if tool == "search_files" else {}
    first = json.loads(_chat(server, tool, **args))
    assert 0 < len(first["files"]) < len(files)
    remaining.pop(0)
    second = json.loads(_chat(server, tool, **args, cursor = first["cursor"]))
    assert first["files"] + second["files"] == files
    assert second["cursor"] is None
    if tool == "list_files":
        assert second["folder_totals"] == {"items": 13, "files": 13, "folders": 0}


def test_dropbox_resumed_totals_require_a_whole_folder():
    from core.inference import mcp_dropbox_pages
    from core.inference.mcp_providers import fit_page

    entries = [{".tag": "file"}] * 11 + [{".tag": "folder"}] * 2

    def split(cursor = "", more = False):
        result = json.dumps({"files": entries, "cursor": "next" if more else None})
        first = fit_page(
            "list_files",
            {"cursor": cursor},
            result,
            "cut",
            lambda text: text if len(json.loads(text)["files"]) <= 12 else "cut",
            oauth_session = "grant",
        )
        return mcp_dropbox_pages.resume(json.loads(first)["cursor"], "grant", "list_files")

    last = split()
    assert last["folder_totals"] == {"items": 13, "files": 11, "folders": 2}
    assert last["files"] == [{".tag": "folder"}]
    small = fit_page("list_files", {}, json.dumps(last), "cut", lambda text: text[:60])
    assert json.loads(small) == {"files": last["files"], "cursor": None}
    assert "folder_totals" not in split(cursor = "previous")
    assert "folder_totals" not in split(more = True)
    entries[0] = {".tag": "deleted"}
    assert "folder_totals" not in split()


def test_dropbox_last_file_and_long_native_cursor_page_separately():
    from core.inference import mcp_dropbox_pages
    from core.inference.mcp_providers import fit_page

    native = "n" * 1800
    result = json.dumps({"files": [{"name": "last"}], "cursor": native})
    page = json.loads(
        fit_page(
            "list_files",
            {"cursor": "studio:previous"},
            result,
            "cut",
            lambda text: text if len(text) <= 1000 else "cut",
            oauth_session = "grant",
        )
    )
    assert page["files"] == [{"name": "last"}]
    rest = mcp_dropbox_pages.resume(page["cursor"], "grant", "list_files")
    assert rest == {"files": [], "cursor": native}


def test_dropbox_split_cursors_are_scoped_and_expire(monkeypatch):
    from core.inference import mcp_dropbox_pages as pages

    cursor = pages.new_cursor()
    assert pages.remember(cursor, "grant", "list_files", {"files": []})
    with pytest.raises(ValueError):
        pages.resume(cursor, "other", "list_files")
    with pytest.raises(ValueError):
        pages.resume(cursor, "grant", "search_files")
    assert pages.resume(cursor, "grant", "list_files") == {"files": []}
    with monkeypatch.context() as account:
        account.setattr(pages, "current_account_id", lambda: "another")
        with pytest.raises(ValueError):
            pages.resume(cursor, "grant", "list_files")
    monkeypatch.setattr(pages, "monotonic", lambda: float("inf"))
    with pytest.raises(ValueError):
        pages.resume(cursor, "grant", "list_files")


def test_dropbox_pages_fit_chat_without_skipping_data(provider_api, monkeypatch):
    from .fixtures.mcp_provider_api import http

    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    original = provider_api.handle
    text = ('line\n"\\É猫' * 2002) + "end"
    names = [str(i) + "x" * 170 for i in range(50)]

    def handle(request):
        if request.url.path.endswith("/files/download"):
            return http.Response(200, content = text.encode())
        if request.url.path.endswith("/files/search_v2"):
            matches = [
                {"metadata": {"metadata": {"name": name, "path_display": "/" + name}}}
                for name in names
            ]
            return http.Response(200, json = {"matches": matches, "has_more": True, "cursor": "next"})
        return original(request)

    monkeypatch.setattr(provider_api, "handle", handle)

    def page(tool, **args):
        output = tools_module.execute_tool(
            f"mcp__{server}__{tool}",
            args,
            context_tokens = 65536,
            result_budget_tokens = 10000,
            timeout = 15,
        )
        assert len(output) <= 16000
        return json.loads(output)

    received = ""
    while True:
        data = page("read_file", path = "/file", offset = len(received))
        assert data["text"]
        received += data["text"]
        if data["next_offset"] is None:
            break
        assert data["next_offset"] == len(received) < len(text)
    assert received == text
    one = page("search_files", query = "x", limit = 50)
    assert one["cursor"] and one["cursor"] != "next"
    two = page("search_files", query = "x", limit = 50, cursor = one["cursor"])
    assert [item["name"] for item in one["files"] + two["files"]] == names
    assert two["cursor"] == "next"


def test_dropbox_chat_refresh_and_sign_out(provider_api):
    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    assert "report.txt" in _chat(server, "list_files")
    assert "report.txt" in _chat(server, "search_files", query = "report")
    provider_api.reject_once = True
    assert "Notes from Dropbox" in _chat(server, "read_file", path = "/report.txt")
    assert provider_api.requests[-1].headers["authorization"] == "Bearer rotated"
    assert json.loads(provider_api.requests[-1].headers["Dropbox-API-Arg"]) == {
        "path": "/report.txt"
    }
    provider_api.status = 403
    result = _chat(server, "list_files")
    assert "Access denied" in result and "private provider error" not in result
    assert _states()[server] == "signed_in"
    asyncio.run(routes.sign_out_mcp_server(server, current_subject = "u"))
    assert _states()[server] == "signed_out"
    assert mcp_client.get_cached_tools(server) is None


def test_github_setup_prefills_read_only_permissions_and_keeps_token_private():
    entry = mcp_connectors.get_connector("github")
    link = urlsplit(entry.token_url)
    assert link.netloc == "github.com" and link.path == "/settings/personal-access-tokens/new"
    query = parse_qs(link.query)
    assert query.pop("name") == ["Unsloth Studio"]
    assert query.pop("description")
    assert query == {key: ["read"] for key in ("contents", "issues", "pull_requests", "metadata")}
    row = _add(
        display_name = "GitHub",
        url = entry.url,
        connector_id = entry.id,
        headers = {"Authorization": "Bearer test-pat"},
    )
    assert "test-pat" not in row.model_dump_json()
    assert row.headers == {"Authorization": ""}


@pytest.mark.parametrize(
    "flags,enabled", [(0, False), (1 << 18, True), (1 << 19, True), (1 << 17, False)]
)
def test_discord_detects_message_content_intent(provider_api, flags, enabled):
    provider_api.discord_flags = flags
    tools = asyncio.run(
        mcp_client.list_tools_async(
            mcp_connectors.DISCORD_URL,
            {"Authorization": "Bot test-bot"},
        )
    )
    assert tools.discord_app["message_content"] is enabled


@pytest.mark.parametrize("connector_id", ["github", "discord", "telegram"])
def test_editing_a_connector_keeps_its_masked_token(studio, connector_id):
    entry = mcp_connectors.get_connector(connector_id)
    original = {"Authorization": entry.token_prefix + "original"}
    row = _add(display_name = entry.name, url = entry.url, connector_id = entry.id, headers = original)
    edited = _update(
        row.id, display_name = "Renamed", url = row.url, use_oauth = False, headers = row.headers
    )
    assert edited.headers == {"Authorization": ""}
    assert mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) == original
    replacement = {"Authorization": entry.token_prefix + "replacement"}
    _update(row.id, headers = replacement)
    assert mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) == replacement
    _update(row.id, headers = None)
    assert not mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id))


@pytest.mark.parametrize("connector_id", ["github", "discord"])
def test_lowercase_authorization_is_masked_and_kept(studio, connector_id):
    entry = mcp_connectors.get_connector(connector_id)
    original = {"authorization": entry.token_prefix + "original", "X-Extra": "1"}
    row = _add(display_name = entry.name, url = entry.url, connector_id = entry.id, headers = original)
    assert row.headers == {"X-Extra": "1", "Authorization": ""}
    _update(row.id, display_name = "Renamed", url = row.url, use_oauth = False, headers = row.headers)
    assert mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) == {
        "X-Extra": "1",
        "Authorization": entry.token_prefix + "original",
    }


@pytest.mark.parametrize("connector_id", ["github", "discord"])
def test_adding_a_header_keeps_the_masked_token(studio, connector_id):
    entry = mcp_connectors.get_connector(connector_id)
    original = {"Authorization": entry.token_prefix + "original"}
    row = _add(display_name = entry.name, url = entry.url, connector_id = entry.id, headers = original)
    edited = _update(
        row.id, url = row.url, use_oauth = False, headers = {"Authorization": "", "X-Extra": "1"}
    )
    assert edited.headers == {"Authorization": "", "X-Extra": "1"}
    assert mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) == {
        **original,
        "X-Extra": "1",
    }
    edited = _update(
        row.id, display_name = "Renamed", url = row.url, use_oauth = False, headers = edited.headers
    )
    assert mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) == {
        **original,
        "X-Extra": "1",
    }
    replacement = entry.token_prefix + "replacement"
    edited = _update(row.id, headers = {**edited.headers, "Authorization": replacement})
    assert mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) == {
        "Authorization": replacement,
        "X-Extra": "1",
    }
    _update(row.id, url = row.url, use_oauth = False, headers = {"Authorization": ""})
    assert mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) == {
        "Authorization": replacement
    }


@pytest.mark.parametrize("edit", [{"url": "https://example.org/mcp"}, {"use_oauth": True}])
def test_masked_token_does_not_follow_a_changed_connection(studio, edit):
    row = _add(
        display_name = "Discord",
        url = mcp_connectors.DISCORD_URL,
        connector_id = "discord",
        headers = {"Authorization": "Bot test-bot"},
    )
    edited = _update(row.id, headers = row.headers, **edit)
    assert edited.connector_id is None
    assert not (mcp_client.parse_server_headers(mcp_servers_db.get_server(row.id)) or {}).get(
        "Authorization"
    )


def test_discord_probe_with_masked_token(provider_api):
    row = _add(
        display_name = "Discord",
        url = mcp_connectors.DISCORD_URL,
        connector_id = "discord",
        headers = {"Authorization": "Bot test-bot"},
    )
    result = asyncio.run(
        routes.test_mcp_server(
            routes.McpServerTestRequest(server_id = row.id, url = row.url, headers = row.headers),
            current_subject = "u",
        )
    )
    assert result.ok and result.tool_count == 4


def test_bot_delivery_mode_and_refusal_change_the_inventory(provider_api, monkeypatch):
    from .fixtures.mcp_provider_api import TELEGRAM_TOKEN, http

    row = _add(
        display_name = "Telegram",
        url = mcp_connectors.TELEGRAM_URL,
        connector_id = "telegram",
        headers = {"Authorization": "Bot " + TELEGRAM_TOKEN},
    )

    def refresh():
        return asyncio.run(routes.refresh_mcp_server_tools(row.id, current_subject = "u"))

    provider_api.telegram_webhook = True
    result = refresh()
    assert result.telegram_webhook and result.tool_count == 1
    assert [t["name"] for t in mcp_client.get_cached_tools(row.id)] == ["send_message"]
    assert not any(r.url.path.endswith("/getUpdates") for r in provider_api.requests)
    provider_api.telegram_webhook = False
    assert refresh().tool_count == 3
    with monkeypatch.context() as patch:
        patch.setattr(provider_api, "handle", lambda req: http.Response(429, json = {}))
        assert not refresh().ok and len(mcp_client.get_cached_tools(row.id)) == 3
        patch.setattr(provider_api, "handle", lambda req: http.Response(401, json = {}))
        # A live tool can be the first place revocation is observed.
        assert "401" in _chat(row.id, "list_chats")
        assert mcp_client.get_cached_tools(row.id) is None
        assert refresh().access_refused
        assert mcp_client.get_cached_tools(row.id) is None
        assert "401" in mcp_client.probe_refusal(row.id)
    assert refresh().tool_count == 3 and not mcp_client.probe_refusal(row.id)


@pytest.mark.parametrize("refused", [True, False])
def test_refresh_cannot_overwrite_a_replacement_after_the_worker_returns(
    studio, monkeypatch, refused
):
    server_id = _add(display_name = "Open", url = "https://open.example/mcp").id
    row = mcp_servers_db.get_server(server_id)
    mcp_client.cache_tools(server_id, [{"name": "old"}])
    replacement = [{"name": "replacement"}]

    async def discover(server):
        if refused:
            raise mcp_client.McpAccessRefused(401)
        return [{"name": "stale"}]

    to_thread = asyncio.to_thread

    async def replace_before_resume(fn, *args):
        result = await to_thread(fn, *args)
        # Interleave the edit between the worker finishing and the coroutine resuming.
        mcp_servers_db.update_server(server_id, {"headers_json": '{"Authorization":"new"}'})
        mcp_client.invalidate_tool_cache(server_id)
        mcp_client.cache_tools(server_id, replacement)
        return result

    monkeypatch.setattr(tools_module, "_discover_mcp_tools", discover)
    monkeypatch.setattr(asyncio, "to_thread", replace_before_resume)
    asyncio.run(tools_module._refresh_mcp_tools(row))
    assert mcp_client.get_cached_tools(server_id) == replacement
    assert not mcp_client.probe_refusal(server_id)
    assert not mcp_client.in_failure_cooloff(server_id)


def test_late_bot_refusal_keeps_the_replacement_inventory(studio, monkeypatch):
    from core.inference.mcp_providers import _Telegram
    from .fixtures.mcp_provider_api import TELEGRAM_TOKEN

    url = mcp_connectors.TELEGRAM_URL
    headers = {"Authorization": "Bot " + TELEGRAM_TOKEN}
    row = _add(display_name = "Telegram", url = url, connector_id = "telegram", headers = headers)
    old = mcp_servers_db.list_servers()
    replacement = [{"name": "send_message"}]
    mcp_servers_db.update_server(
        row.id, {"headers_json": json.dumps({"Authorization": "Bot 123:" + "x" * 30})}
    )
    mcp_client.invalidate_tool_cache(row.id)
    mcp_client.cache_tools(row.id, replacement)
    # The worker enumerated servers just before the user replaced the token.
    monkeypatch.setattr(mcp_servers_db, "list_servers", lambda: old)
    with pytest.raises(mcp_client.BotTokenRefused):
        asyncio.run(_Telegram(headers).refused(url))
    assert mcp_client.get_cached_tools(row.id) == replacement
    assert not mcp_client.probe_refusal(row.id)
    assert not mcp_client.in_failure_cooloff(row.id)


def test_workbook_preserves_sheet_names_formulas_and_zero():
    import io
    import zipfile
    from core.inference.mcp_provider_files import _text

    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(
            "xl/workbook.xml",
            '<workbook xmlns:r="urn:r"><sheet r:id="r1" name="Invoice"/><sheet r:id="r2" name="Other"/></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships><Relationship Id="r1" Target="/xl/worksheets/sheet1.xml"/><Relationship Id="r2" Target="worksheets/sheet2.xml"/></Relationships>',
        )
        archive.writestr(
            "xl/worksheets/sheet1.xml", '<worksheet><c r="B4"><f>SUM(B2:B3)</f><v/></c></worksheet>'
        )
        archive.writestr(
            "xl/worksheets/sheet2.xml",
            '<worksheet><c r="C1"><f>1-1</f><v>0</v></c>'
            '<c r="C2" t="str"><f>IF(TRUE,"","x")</f><v/></c></worksheet>',
        )
    assert _text(data.getvalue()).splitlines() == [
        "Invoice",
        "B4 =SUM(B2:B3) [cached result unavailable]",
        "Other",
        "C1 0",
    ]


def test_office_preview_keeps_display_values_tab_order_and_separators():
    import io
    import zipfile
    from core.inference.mcp_provider_files import _text

    def office(files):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for path, xml in files.items():
                archive.writestr(path, xml)
        return _text(data.getvalue()).splitlines()

    assert office(
        {
            "word/document.xml": "<document><p><pPr><tabs><tab/></tabs></pPr>"
            "<r><t>Name</t><tab/><t>Value</t><br/><t>next</t></r></p></document>"
        }
    ) == ["Name\tValue", "next"]
    assert office(
        {
            "xl/workbook.xml": '<workbook xmlns:r="urn:r"><sheet r:id="r2" name="Second"/>'
            '<sheet r:id="r1" name="First"/></workbook>',
            "xl/_rels/workbook.xml.rels": '<Relationships><Relationship Id="r1" Target="worksheets/sheet1.xml"/>'
            '<Relationship Id="r2" Target="worksheets/sheet2.xml"/></Relationships>',
            "xl/styles.xml": '<styleSheet><numFmts><numFmt numFmtId="164" formatCode="0.00%"/></numFmts>'
            '<cellXfs><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/></cellXfs></styleSheet>',
            "xl/worksheets/sheet1.xml": '<worksheet><c r="A1" s="1"><v>45000</v></c>'
            '<c r="B1" s="2"><v>0.1234</v></c><c r="C1" t="b"><v>1</v></c>'
            '<c r="D1" s="9"><v>7</v></c></worksheet>',
            "xl/worksheets/sheet2.xml": '<worksheet><c r="A1"><v>1</v></c></worksheet>',
        }
    ) == ["Second", "A1 1", "First", "A1 2023-03-15", "B1 12.34%", "C1 TRUE", "D1 7"]


def test_discord_thread_pages_are_stable(provider_api, monkeypatch):
    from .fixtures.mcp_provider_api import http

    server = _add(
        display_name = "Discord",
        url = mcp_connectors.DISCORD_URL,
        connector_id = "discord",
        headers = {"Authorization": "Bot test-bot"},
    ).id
    original = provider_api.handle
    threads = [{"id": str(i), "name": f"thread-{i}"} for i in range(102, 0, -1)]

    def handle(request):
        if request.url.path.endswith("/threads/active"):
            threads.reverse()
            return http.Response(200, json = {"threads": threads})
        return original(request)

    monkeypatch.setattr(provider_api, "handle", handle)
    assert asyncio.run(routes.refresh_mcp_server_tools(server, current_subject = "u")).ok
    after, ids = "", []
    for _ in range(3):
        data = json.loads(_chat(server, "list_active_threads", server_id = "123", after = after))
        ids.extend(int(t["id"]) for t in data["threads"])
        after = data["next_after"]
    assert after is None and ids == list(range(1, 103))


def test_discord_bot_chat_and_access(provider_api):
    url = mcp_connectors.DISCORD_URL
    with pytest.raises(ValueError):
        asyncio.run(mcp_client.list_tools_async(url, {"Authorization": "Bot wrong"}))
    row = _add(
        display_name = "Discord",
        url = url,
        connector_id = "discord",
        headers = {"Authorization": "Bot test-bot"},
    )
    assert "test-bot" not in row.model_dump_json()
    result = asyncio.run(routes.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert result.ok and result.tool_count == 4
    assert result.discord_app.application_id == "123456789012345678"
    assert result.discord_app.message_content
    assert "test-bot" not in result.model_dump_json()
    assert "Studio" in _chat(row.id, "list_servers")
    assert "general" in _chat(row.id, "list_channels", server_id = "123")
    assert "plans" in _chat(row.id, "list_active_threads", server_id = "123")
    assert "Team update" in _chat(row.id, "read_messages", channel_id = "456")
    assert "Only server channels" in _chat(row.id, "read_messages", channel_id = "789")
    _update(row.id, disabled_tools = ["read_messages"])
    assert "turned off" in _chat(row.id, "read_messages", channel_id = "456")


def test_discord_files_embeds_and_stickers_reach_the_model(provider_api, monkeypatch):
    from .fixtures.mcp_provider_api import http

    server = _add(
        display_name = "Discord",
        url = mcp_connectors.DISCORD_URL,
        connector_id = "discord",
        headers = {"Authorization": "Bot test-bot"},
    ).id
    cdn = "https://cdn.discordapp.com/attachments/456/9/q3-report.pdf?ex=6a&is=6b&hm=" + "c" * 64

    def message(
        i,
        content = "",
        **extra,
    ):
        return {
            "id": str(i),
            "timestamp": f"2026-12-21T10:0{i}:00+00:00",
            "content": content,
            "author": {"username": "bob"},
            "attachments": [],
            "embeds": [],
            **extra,
        }

    report = {
        "id": "9",
        "filename": "q3-report.pdf",
        "size": 182044,
        "content_type": "application/pdf",
        "url": cdn,
        "proxy_url": cdn.replace("cdn.discordapp.com", "media.discordapp.net"),
    }
    files = message(6, attachments = [report, {**report, "id": "10", "filename": "chart.png"}])
    build = "https://ci.example/1?sig=" + "a" * 400
    embed = message(
        5,
        embeds = [
            {
                "type": "rich",
                "title": "Build failed",
                "description": "x" * 4000,
                "url": build,
                "color": 1,
            }
        ],
    )
    sticker = message(4, sticker_items = [{"id": "7", "name": "Wave", "format_type": 1}])
    link = message(
        3,
        "see https://example.com",
        embeds = [{"type": "link", "title": "Example", "url": "https://example.com"}],
    )
    text = message(2, "here is the report")
    blank = message(1)
    pages = {"page": [files, embed, sticker, link, text, blank]}
    original = provider_api.handle

    def handle(request):
        if request.url.path == "/api/v10/channels/456/messages":
            provider_api.requests.append(request)
            return http.Response(200, json = pages["page"])
        return original(request)

    monkeypatch.setattr(provider_api, "handle", handle)
    assert asyncio.run(routes.refresh_mcp_server_tools(server, current_subject = "u")).ok

    def plain(row):
        return {**{k: row[k] for k in ("id", "timestamp", "content")}, "author": "bob"}

    shown_files = [
        {"filename": name, "content_type": "application/pdf", "size": 182044}
        for name in ("q3-report.pdf", "chart.png")
    ]
    shown_embed = {
        "title": "Build failed",
        "description": "x" * 300,
        "url": build,
    }
    raw = _chat(server, "read_messages", channel_id = "456")
    assert "hm=" not in raw and "discordapp" not in raw
    assert json.loads(raw) == [
        {**plain(files), "attachments": shown_files},
        {**plain(embed), "embeds": [shown_embed]},
        {**plain(sticker), "stickers": ["Wave"]},
        plain(link),
        plain(text),
        plain(blank),
    ]

    pages["page"] = [files, embed, sticker, blank]
    raw = _chat(server, "read_messages", channel_id = "456")
    assert "hm=" not in raw and "discordapp" not in raw
    assert json.loads(raw) == {
        "notice": "No text available.",
        "message_count": 4,
        "visible_attachments": 2,
        "messages": [
            {**plain(files), "attachments": shown_files},
            {**plain(embed), "embeds": [shown_embed]},
            {**plain(sticker), "stickers": ["Wave"]},
        ],
    }

    pages["page"] = [sticker, blank]
    assert json.loads(_chat(server, "read_messages", channel_id = "456")) == {
        "notice": "No text available. Check Message Content Intent and Read Message History.",
        "message_count": 2,
        "visible_attachments": 0,
        "messages": [{**plain(sticker), "stickers": ["Wave"]}],
    }

    alert = message(9, embeds = [{"type": "rich", "fields": [{"name": "Status", "value": "firing"}]}])
    poll = message(8, poll = {"question": {"text": "Lunch?"}, "answers": []})
    chart = {"type": "rich", "image": {"url": cdn}}
    picture = message(7, embeds = [chart, {"type": "rich", "footer": {"text": "v1"}}])
    pages["page"] = [alert, poll, picture, blank]
    assert json.loads(_chat(server, "read_messages", channel_id = "456")) == {
        "notice": "No text available.",
        "message_count": 4,
        "visible_attachments": 0,
        "messages": [
            {**plain(alert), "embeds": [{"fields": "Status: firing"}]},
            {**plain(poll), "poll": "Lunch?"},
            {**plain(picture), "embeds": [{"type": "image"}, {"type": "rich"}]},
        ],
    }

    sent = {"timestamp": "2026-12-20T10:00:00+00:00", "content": "see attached"}
    forward = message(7, message_snapshots = [{"message": {**sent, "attachments": [report]}}])
    hidden = message(6, message_snapshots = [{"message": {**sent, "content": ""}}])
    pages["page"] = [forward, hidden]
    raw = _chat(server, "read_messages", channel_id = "456")
    assert "hm=" not in raw and "discordapp" not in raw
    assert json.loads(raw) == [
        {**plain(forward), "forwarded": [{**sent, "attachments": shown_files[:1]}]},
        plain(hidden),
    ]

    pages["page"] = [blank]
    assert json.loads(_chat(server, "read_messages", channel_id = "456")) == {
        "notice": "No text available. Check Message Content Intent and Read Message History.",
        "message_count": 1,
        "visible_attachments": 0,
        "before": "1",
    }


def test_telegram_files_and_media_reach_the_model(provider_api, monkeypatch):
    from .fixtures.mcp_provider_api import TELEGRAM_TOKEN, http

    server = _add(
        display_name = "Telegram",
        url = mcp_connectors.TELEGRAM_URL,
        connector_id = "telegram",
        headers = {"Authorization": "Bot " + TELEGRAM_TOKEN},
    ).id
    file = {"file_id": "BQACAgQAAxkBAAIBB2", "file_unique_id": "AgADdQ", "file_size": 48213}
    pdf = {**file, "file_name": "invoice_march.pdf", "mime_type": "application/pdf"}
    gif = {**file, "file_name": "cat.mp4", "mime_type": "video/mp4", "duration": 3}
    song = {"duration": 201, "performer": "Nina", "title": "Song", "file_name": "s.mp3"}
    sizes = [{**file, "width": 90, "height": 67}, {**file, "width": 1280, "height": 960}]
    place = {"latitude": 52.52, "longitude": 13.4}
    shown_pdf = {"type": "document", "file_name": "invoice_march.pdf"}
    kinds = [
        ({"text": "hi, sending the invoice now"}, None),
        ({"document": pdf}, shown_pdf),
        ({"document": pdf, "caption": "March"}, shown_pdf),
        ({"photo": sizes}, {"type": "photo"}),
        ({"photo": sizes, "caption": "the receipt"}, {"type": "photo"}),
        ({"voice": {**file, "duration": 7}}, {"type": "voice", "duration": 7}),
        (
            {"video": {**file, "duration": 12, "width": 640, "file_name": "demo.mp4"}},
            {"type": "video", "file_name": "demo.mp4", "duration": 12},
        ),
        (
            {"video_note": {**file, "length": 240, "duration": 5}},
            {"type": "video_note", "duration": 5},
        ),
        ({"audio": {**file, **song}}, {"type": "audio", **song}),
        (
            {"animation": {**gif, "width": 320}, "document": gif},
            {"type": "animation", "file_name": "cat.mp4", "duration": 3},
        ),
        (
            {"sticker": {**file, "type": "regular", "emoji": "👍"}},
            {"type": "sticker", "emoji": "👍"},
        ),
        (
            {"contact": {"phone_number": "+15550100", "first_name": "Cy", "user_id": 5}},
            {"type": "contact", "first_name": "Cy", "phone_number": "+15550100"},
        ),
        ({"location": {**place, "horizontal_accuracy": 9.5}}, {"type": "location", **place}),
        (
            {
                "venue": {"location": place, "title": "HQ", "address": "1 Main St"},
                "location": place,
            },
            {"type": "venue", "title": "HQ", "address": "1 Main St"},
        ),
        (
            {"poll": {"id": "9", "question": "Lunch?", "options": [{"text": "Yes"}]}},
            {"type": "poll", "question": "Lunch?"},
        ),
        (
            {"checklist": {"title": "Launch", "tasks": [{"id": 1, "text": "Ship"}]}},
            {"type": "checklist", "title": "Launch"},
        ),
        (
            {"game": {"title": "Chess", "description": "d", "photo": sizes}},
            {"type": "game", "title": "Chess"},
        ),
        ({"paid_media": {"star_count": 5, "paid_media": []}}, {"type": "paid_media"}),
        ({"story": {"chat": {"id": 1, "type": "private"}, "id": 3}}, {"type": "story"}),
    ]
    chat = {"id": 4242, "type": "private", "first_name": "Ann", "username": "ann_l"}
    updates = [
        {
            "update_id": i,
            "message": {"message_id": i, "date": i, "chat": chat, "from": chat, **body},
        }
        for i, (body, _) in enumerate(kinds, 1)
    ]
    original = provider_api.handle

    def handle(request):
        if request.url.path.endswith("/getUpdates"):
            return http.Response(200, json = {"ok": True, "result": updates})
        return original(request)

    monkeypatch.setattr(provider_api, "handle", handle)
    assert asyncio.run(routes.refresh_mcp_server_tools(server, current_subject = "u")).ok
    raw = _chat(server, "read_messages", limit = 50)
    assert "file_id" not in raw and "BQACAgQAAxkBAAIBB2" not in raw and TELEGRAM_TOKEN not in raw
    rows = json.loads(raw)[::-1]
    shown_chat = {k: chat[k] for k in ("id", "type", "username", "first_name")}
    for i, (row, (body, attachment)) in enumerate(zip(rows, kinds, strict = True), 1):
        expected = {
            "message_id": i,
            "date": i,
            "chat": shown_chat,
            "from": "ann_l",
            "text": body.get("text") or body.get("caption") or "",
        }
        if attachment:
            expected["attachments"] = [attachment]
        assert row == expected
    assert list(rows[0]) == ["message_id", "date", "chat", "from", "text"]


@pytest.mark.parametrize("cancel_first", [False, True])
def test_telegram_cancelling_one_reader_keeps_the_other_polling(monkeypatch, cancel_first):
    from core.inference.mcp_providers import _Telegram
    from .fixtures.mcp_provider_api import TELEGRAM_TOKEN

    async def read():
        started, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def request(self, method, **params):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return [{"message": {"chat": {"id": 77}, "message_thread_id": 123}}]

        monkeypatch.setattr(_Telegram, "request", request)
        headers = {"Authorization": "Bot " + TELEGRAM_TOKEN}
        first = asyncio.create_task(_Telegram(headers).messages())
        await started.wait()
        second = asyncio.create_task(_Telegram(headers).messages())
        await asyncio.sleep(0)
        assert calls == 1
        cancelled, remaining = (first, second) if cancel_first else (second, first)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        release.set()
        messages = await asyncio.wait_for(remaining, 5)
        assert messages[0]["message_thread_id"] == 123
        assert calls == (2 if cancel_first else 1)

    asyncio.run(read())


def test_telegram_forum_topic_round_trip(provider_api, monkeypatch):
    from .fixtures.mcp_provider_api import TELEGRAM_TOKEN, http

    server = _add(
        display_name = "Telegram",
        url = mcp_connectors.TELEGRAM_URL,
        connector_id = "telegram",
        headers = {"Authorization": "Bot " + TELEGRAM_TOKEN},
    ).id
    original = provider_api.handle

    def handle(request):
        if request.url.path.endswith("/getUpdates"):
            updates = [
                {
                    "message": {
                        "message_id": i,
                        "chat": {"id": -1234, "type": "supergroup"},
                        "message_thread_id": topic,
                        "is_topic_message": True,
                        "text": "Status?",
                    }
                }
                for i, topic in enumerate((777, 999), 1)
            ]
            plain = {"message_id": 3, "chat": {"id": -55, "type": "supergroup"}}
            updates.append({"message": {**plain, "message_thread_id": 2, "text": "Re"}})
            return http.Response(200, json = {"ok": True, "result": updates})
        return original(request)

    monkeypatch.setattr(provider_api, "handle", handle)
    assert asyncio.run(routes.refresh_mcp_server_tools(server, current_subject = "u")).ok
    messages = json.loads(_chat(server, "read_messages"))
    assert [row.get("message_thread_id") for row in messages] == [None, 999, 777]
    reply = {"chat_id": "-1234", "text": "Ready", "message_thread_id": 777}
    assert json.loads(_chat(server, "send_message", **reply))["sent"]
    assert "positive" in _chat(server, "send_message", **{**reply, "message_thread_id": 0})
    assert provider_api.telegram_sent == [reply]


def test_telegram_bot_reads_recent_messages_and_replies_without_exposing_its_token(
    provider_api, caplog
):
    import logging

    from .fixtures.mcp_provider_api import TELEGRAM_TOKEN

    url = mcp_connectors.TELEGRAM_URL
    for wrong in ("Bot nope", "Bot 123456:" + "B" * 35):
        with pytest.raises(ValueError) as refused:
            asyncio.run(mcp_client.list_tools_async(url, {"Authorization": wrong}))
        assert "B" * 35 not in str(refused.value)
    row = _add(
        display_name = "Telegram",
        url = url,
        connector_id = "telegram",
        headers = {"Authorization": "Bot " + TELEGRAM_TOKEN},
    )
    assert TELEGRAM_TOKEN not in row.model_dump_json()
    result = asyncio.run(routes.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert result.ok and result.tool_count == 3
    assert mcp_client.get_cached_tools(row.id).account == "@studio_bot"
    summary = {
        tool["name"]: tool for tool in routes.list_mcp_server_tools(row.id, current_subject = "u")
    }
    assert summary["read_messages"]["readOnly"] and not summary["send_message"]["readOnly"]

    chats = _chat(row.id, "list_chats")
    assert "Launch" in chats and "Ada_L" in chats
    newest_first = _chat(row.id, "read_messages")
    assert newest_first.index("ship it") < newest_first.index("older note")
    one_chat = _chat(row.id, "read_messages", chat_id = "@ada_l")
    assert "ship it" in one_chat and "older note" not in one_chat
    assert "No recent messages" in _chat(row.id, "read_messages", chat_id = "5")
    assert "numeric Telegram chat ID" in _chat(row.id, "read_messages", chat_id = "../getMe")

    assert '"sent":true' in _chat(row.id, "send_message", chat_id = "77", text = " on it ").replace(
        " ", ""
    )
    assert provider_api.telegram_sent == [{"chat_id": "77", "text": "on it"}]
    assert "1 to 4096" in _chat(row.id, "send_message", chat_id = "77", text = " ")
    _update(row.id, disabled_tools = ["send_message"])
    assert "turned off" in _chat(row.id, "send_message", chat_id = "77", text = "again")
    assert len(provider_api.telegram_sent) == 1

    provider_api.telegram_backlog = 150
    full = _chat(row.id, "read_messages")
    assert "oldest 100" in full and "backlog" in full
    sent = [
        json.loads(r.content or b"{}")
        for r in provider_api.requests
        if r.url.path.endswith("/getUpdates")
    ]
    assert all("offset" not in body and "allowed_updates" not in body for body in sent)
    provider_api.telegram_backlog = 0

    provider_api.telegram_webhook = True
    assert "webhook" in _chat(row.id, "read_messages")
    record = logging.LogRecord(
        "httpx",
        logging.INFO,
        "",
        0,
        "HTTP Request: %s %s",
        ("POST", f"{url}/bot{TELEGRAM_TOKEN}/getMe"),
        None,
    )
    logging.getLogger("httpx").filter(record)
    assert TELEGRAM_TOKEN not in record.getMessage() and "/bot***/getMe" in record.getMessage()
    assert TELEGRAM_TOKEN not in caplog.text


def test_dropbox_rejected_retry_requires_new_login(provider_api):
    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    provider_api.status = 401
    assert "Reconnect" in _chat(server, "list_files")
    assert _states()[server] == "signed_out"
    assert mcp_client.get_cached_tools(server) is None
    before = len(provider_api.requests)
    assert "Sign in" in _chat(server, "list_files")
    assert len(provider_api.requests) == before


def test_late_dropbox_refusal_preserves_rotated_token(provider_api):
    from core.inference import mcp_provider_auth

    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    url = mcp_connectors.DROPBOX_URL
    oauth = _kwargs(server)
    catalog = mcp_client.get_cached_tools(server)

    async def rotate():
        previous = await mcp_provider_auth.bearer(url, oauth)
        current = await mcp_provider_auth.bearer(url, oauth, refused = previous)
        assert current != previous
        await mcp_provider_auth.bearer(url, oauth, refused = previous, final_refusal = True)
        assert await mcp_provider_auth.bearer(url, oauth) == current

    asyncio.run(rotate())
    assert mcp_client.get_cached_tools(server) is catalog
    assert _states()[server] == "signed_in"


def test_dropbox_refused_permissions_and_revoked_access(provider_api):
    server = _provider_row("dropbox")
    provider_api.missing_scope = True
    asyncio.run(_provider_login(server, provider_api))
    assert _states()[server] == "signed_out"
    assert mcp_client.get_cached_tools(server) is None
    provider_api.missing_scope = False
    asyncio.run(_provider_login(server, provider_api))
    provider_api.reject_once = provider_api.reject_refresh = True
    probe = asyncio.run(routes.refresh_mcp_server_tools(server, current_subject = "u"))
    assert not probe.ok and probe.sign_in_required
    assert _states()[server] == "signed_out"
    assert mcp_client.get_cached_tools(server) is None


def test_provider_file_previews():
    from io import BytesIO
    from zipfile import ZipFile
    from core.inference.mcp_provider_files import extract

    def preview(files):
        buf = BytesIO()
        with ZipFile(buf, "w") as archive:
            for path, data in files.items():
                archive.writestr(path, data)
        return asyncio.run(extract(buf.getvalue(), 0))["text"]

    assert "Hello" in preview({"word/document.xml": "<document><p><t>Hello</t></p></document>"})
    cells = '<c r="A1" t="s"><v>0</v></c><c r="B1"><v>42</v></c><c r="C1" t="s"/>'
    sheet = preview(
        {
            "xl/sharedStrings.xml": "<sst><si><t>Revenue</t></si></sst>",
            "xl/worksheets/sheet1.xml": f"<worksheet><row>{cells}</row></worksheet>",
        }
    )
    assert "A1 Revenue" in sheet and "B1 42" in sheet
    assert asyncio.run(extract(b"x" * 17000, 0))["next_offset"] == 16000
    assert asyncio.run(extract(b"hello", 2)) == {"text": "llo", "next_offset": None}
    with pytest.raises(ValueError):
        asyncio.run(extract(b"\x00", 0))


def test_dropbox_office_file_is_parsed_once_for_all_its_parts(provider_api, monkeypatch):
    import io
    import zipfile
    from collections import OrderedDict
    from core.inference import mcp_provider_files as files, tools
    from .fixtures.mcp_provider_api import http

    def workbook(word):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            cells = "".join(
                f'<c r="A{n}" t="inlineStr"><is><t>{word} {n}</t></is></c>' for n in range(1, 4001)
            )
            archive.writestr("xl/worksheets/sheet1.xml", f"<worksheet>{cells}</worksheet>")
        return data.getvalue()

    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    original = provider_api.handle
    content, status, downloads, parses = workbook("first"), 200, [], []

    def handle(request):
        if request.url.path.endswith("/files/download"):
            downloads.append(request)
            return http.Response(status, content = content)
        return original(request)

    office_text = files._office_text
    monkeypatch.setattr(provider_api, "handle", handle)
    monkeypatch.setattr(files, "_office_text", lambda a: parses.append(1) or office_text(a))
    monkeypatch.setattr(tools, "_WEB_PDF_TEXTS", OrderedDict())

    def read(offset = 0):
        return json.loads(_chat(server, "read_file", path = "/book.xlsx", offset = offset))

    text, offset, reads = "", 0, 0
    while offset is not None:
        part = read(offset)
        text, offset, reads = text + part["text"], part["next_offset"], reads + 1
    assert text == "sheet1\n" + "".join(f"A{n} first {n}\n" for n in range(1, 4001))
    # Dropbox decides on every part whether this account may still read the file.
    assert reads > 3 and len(downloads) == reads and len(parses) == 1
    status = 403
    assert "Access denied" in _chat(server, "read_file", path = "/book.xlsx", offset = 0)
    status, content = 200, workbook("second")
    assert "A1 second 1" in read()["text"] and len(parses) == 2
    for n in range(tools._WEB_PDF_TEXTS_MAX + 1):
        content = workbook(f"file{n}")
        assert f"A1 file{n} 1" in read()["text"]
    assert len(tools._WEB_PDF_TEXTS) == tools._WEB_PDF_TEXTS_MAX


def test_an_unreadable_office_file_fails_on_every_read():
    import io
    import zipfile
    from core.inference import mcp_provider_files as files

    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("ppt/presentation.xml", "<p/>")
    for _ in range(2):
        with pytest.raises(ValueError, match = "Could not read the file"):
            asyncio.run(files.extract(data.getvalue(), 0))


def test_provider_pdf_reads_pages_past_the_web_fetch_cap(monkeypatch):
    import fitz
    from core.inference.mcp_provider_files import extract
    from core.rag import parsers

    parses = []
    real = parsers.parse_pdf_bytes
    monkeypatch.setattr(
        parsers,
        "parse_pdf_bytes",
        lambda *a, **k: parses.append(k["first_page"]) or real(*a, **k),
    )

    doc = fitz.open()
    for n in range(1, 61):
        doc.new_page().insert_text((72, 72), [f"Key fact #{n}."] * 30)
    data = doc.tobytes()
    doc.close()

    text, offset, reads = "", 0, 0
    while offset is not None:
        part = asyncio.run(extract(data, offset))
        if not reads:
            assert parses == [0]
        text += part["text"]
        offset = part["next_offset"]
        reads += 1
    assert reads > 1 and parses == [0, 50]
    assert all(f"## Page {n}\n" in text and f"Key fact #{n}." in text for n in (1, 50, 51, 60))
    assert "capped" not in text

    doc = fitz.open()
    for _ in range(51):
        doc.new_page()
    scanned = doc.tobytes()
    doc.close()
    assert asyncio.run(extract(scanned, 0)) == {
        "text": "(PDF contains no extractable text)",
        "next_offset": None,
    }


def test_provider_pdf_without_text_parses_few_batches_and_stops(monkeypatch):
    import threading
    from core.inference.mcp_provider_files import extract
    from core.rag import parsers

    batches = []

    def blank(data, *, first_page, max_pages):
        batches.append((first_page, max_pages))
        return [], 5000

    monkeypatch.setattr(parsers, "parse_pdf_bytes", blank)
    asyncio.run(extract(b"%PDF-blank", 0))
    assert len(batches) < 10
    assert all(a + n == b for (a, n), (b, _) in zip(batches, batches[1:]))
    assert sum(batches[-1]) >= 5000

    started, release, parses = threading.Event(), threading.Event(), []

    def slow(data, *, first_page, max_pages):
        parses.append(first_page)
        started.set()
        release.wait(10)
        return [], 5000

    monkeypatch.setattr(parsers, "parse_pdf_bytes", slow)

    async def stop():
        task = asyncio.create_task(extract(b"%PDF-stopped", 0))
        await asyncio.to_thread(started.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()

    asyncio.run(stop())
    assert parses == [0]


@pytest.mark.parametrize("managed", [False, True])
def test_dropbox_no_redirect_pkce_and_refresh(provider_api, monkeypatch, managed):
    import base64
    import hashlib
    from models.mcp_servers import McpDropboxCode

    monkeypatch.delenv("UNSLOTH_DROPBOX_MCP_CLIENT_SECRET", raising = False)
    monkeypatch.delenv("UNSLOTH_DROPBOX_MCP_CLIENT_ID", raising = False)
    if managed:
        monkeypatch.setenv("UNSLOTH_DROPBOX_MCP_CLIENT_ID", "dropbox-public")
    monkeypatch.setenv(
        "UNSLOTH_DROPBOX_MCP_REDIRECT_URI", "https://other.example/api/mcp/servers/oauth/callback"
    )
    entry = next(c for c in mcp_connectors.catalog() if c["id"] == "dropbox")
    assert entry["needs_client"] is not managed
    server = _create(
        entry["url"], connector_id = "dropbox", oauth_client_id = None if managed else "dropbox-public"
    )

    async def exercise():
        flow = await _start(server)
        assert flow["status"] == "waiting" and flow["dropbox_code_required"]
        query = parse_qs(urlsplit(flow["authorization_url"]).query)
        assert query["client_id"] == ["dropbox-public"]
        assert query["code_challenge_method"] == ["S256"]
        assert query["token_access_type"] == ["offline"]
        assert set(query["scope"][0].split()) == {
            "account_info.read",
            "files.metadata.read",
            "files.content.read",
        }
        assert not {"client_secret", "redirect_uri", "state", "code_verifier"}.intersection(query)
        key = flow["flow_id"]
        live = mcp_connectors.get_flow(key)
        assert live.state is None
        payload = McpDropboxCode(code = " approved-code ")
        with pytest.raises(HTTPException) as error:
            await routes.submit_dropbox_code(key, payload, current_subject = "u", via_api_key = True)
        assert error.value.status_code == 403
        with monkeypatch.context() as patch:
            patch.setattr(mcp_connectors, "_account", lambda: "someone-else")
            with pytest.raises(HTTPException) as error:
                await routes.submit_dropbox_code(key, payload, current_subject = "u")
            assert error.value.status_code == 404
        with pytest.raises(HTTPException) as error:
            await routes.submit_dropbox_code(
                key, McpDropboxCode(code = "https://example.com"), current_subject = "u"
            )
        assert error.value.status_code == 400
        await routes.submit_dropbox_code(key, payload, current_subject = "u")
        with pytest.raises(HTTPException) as error:
            await routes.submit_dropbox_code(key, payload, current_subject = "u")
        assert error.value.status_code == 409
        await asyncio.wait_for(live.task, 10)
        assert live.status == "connected", live.error
        assert "approved-code" not in json.dumps(live.public())
        exchange = next(r for r in provider_api.requests if r.url.path.endswith("/token"))
        form = parse_qs(exchange.content.decode())
        assert form["code"] == ["approved-code"] and "redirect_uri" not in form
        digest = hashlib.sha256(form["code_verifier"][0].encode()).digest()
        assert base64.urlsafe_b64encode(digest).decode().rstrip("=") == query["code_challenge"][0]

    asyncio.run(exercise())
    provider_api.reject_once = True
    assert "Notes from Dropbox" in _chat(server, "read_file", path = "/report.txt")
    assert provider_api.requests[-1].headers["authorization"] == "Bearer rotated"


def test_dropbox_public_client_registered_callback_and_fallback(provider_api, monkeypatch):
    from models.mcp_servers import McpDropboxCode

    monkeypatch.setenv("UNSLOTH_DROPBOX_MCP_CLIENT_ID", "dropbox-public")
    monkeypatch.delenv("UNSLOTH_DROPBOX_MCP_CLIENT_SECRET", raising = False)
    monkeypatch.setenv("UNSLOTH_DROPBOX_MCP_REDIRECT_URI", CALLBACK)
    server = _create(mcp_connectors.DROPBOX_URL, connector_id = "dropbox")
    query = asyncio.run(_provider_login(server, provider_api))
    assert query["client_id"] == ["dropbox-public"]

    async def retry():
        monkeypatch.delenv("UNSLOTH_DROPBOX_MCP_REDIRECT_URI")
        started = await _start(server, fresh = True)
        key = started["flow_id"]
        assert started["dropbox_code_required"]
        assert "force_reapprove=true" in started["authorization_url"]
        await routes.submit_dropbox_code(
            key, McpDropboxCode(code = "invalid-code"), current_subject = "u"
        )
        flow = mcp_connectors.get_flow(key)
        await asyncio.wait_for(flow.task, 10)
        assert flow.status == "failed" and "invalid-code" not in flow.error
        pending = await _start(server)
        await routes.cancel_oauth_flow(pending["flow_id"], current_subject = "u")
        with pytest.raises(HTTPException) as error:
            await routes.submit_dropbox_code(
                pending["flow_id"], McpDropboxCode(code = "late"), current_subject = "u"
            )
        assert error.value.status_code == 409

    asyncio.run(retry())


def test_discovery_after_scoped_consent_uses_the_probe_timeout(studio, monkeypatch):
    seen = {}

    async def signed_in(*_args, **_kwargs):
        return None

    async def list_tools(**kwargs):
        seen["timeout"] = kwargs["timeout"]
        return []

    async def state(*_args, **_kwargs):
        return "signed_in"

    monkeypatch.setattr(mcp_connectors, "_scoped_sign_in", signed_in)
    monkeypatch.setattr(mcp_client, "list_tools_async", list_tools)
    monkeypatch.setattr(mcp_client, "oauth_sign_in_state", state)
    row = mcp_servers_db.get_server(_google_row().id)
    flow = mcp_connectors.SignInFlow(row["id"], CALLBACK, "Gmail")
    asyncio.run(mcp_connectors._list_signed_in(row, flow, {}))
    assert seen["timeout"] == mcp_client.probe_timeout(row["url"], True, "web")
    assert seen["timeout"] < mcp_connectors.SIGN_IN_WINDOW_SECONDS


def test_the_sse_transport_cache_keeps_path_case_and_query_apart():
    key = mcp_client._transport_key
    assert key("HTTPS://Example.com/mcp/") == key("https://example.com/mcp")
    assert key("https://example.com/mcp?server=legacy") != key(
        "https://example.com/mcp?server=modern"
    )
    assert key("https://example.com/Legacy") != key("https://example.com/legacy")


def test_tool_switches_merge_independent_tabs(studio):
    server = _add(display_name = "Issues", url = "https://example.invalid/mcp")
    _update(server.id, disable_tools = ["write"])
    second = _update(server.id, disable_tools = ["read"])
    assert second.disabled_tools == ["read", "write"]
    assert _update(server.id, enable_tools = ["read"]).disabled_tools == ["write"]


def test_pending_retry_does_not_replace_a_saved_account(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    existing = _create(url)
    first = _create(url, pending_setup = True)
    assert not mcp_servers_db.get_server(first)["is_enabled"]
    retry = _create(url, pending_setup = True)
    assert mcp_servers_db.get_server(first) is None
    assert asyncio.run(_sign_in(retry, oauth_server)).status == "connected"
    assert mcp_servers_db.get_server(retry)["is_enabled"]
    _create(url, pending_setup = True)
    assert _states()[retry] == "signed_in"
    assert mcp_servers_db.get_server(existing)


def test_token_conversion_waits_for_consent(studio, oauth_server):
    row = _add(
        display_name = "Work",
        url = "https://work.example/mcp",
        headers = {"Authorization": "Bearer demo"},
    )
    original = mcp_servers_db.get_server(row.id)
    url = f"{oauth_server}/mcp"

    async def convert():
        payload = McpOAuthStart(
            callback_url = CALLBACK, edits = McpServerUpdate(url = url, use_oauth = True)
        )
        flow = await routes.start_oauth_sign_in(row.id, payload, current_subject = "u")
        assert flow["status"] == "waiting"
        assert mcp_servers_db.get_server(row.id) == original
        await routes.cancel_oauth_flow(flow["flow_id"], current_subject = "u")
        assert mcp_servers_db.get_server(row.id) == original
        flow = await routes.start_oauth_sign_in(row.id, payload, current_subject = "u")
        assert (await _finish(flow, oauth_server, allow = False)).status == "failed"
        assert mcp_servers_db.get_server(row.id) == original
        flow = await routes.start_oauth_sign_in(row.id, payload, current_subject = "u")
        assert (await _finish(flow, oauth_server)).status == "connected"

    asyncio.run(convert())
    saved = mcp_servers_db.get_server(row.id)
    assert saved["url"] == url and saved["use_oauth"] and not saved["headers_json"]
    assert _states()[row.id] == "signed_in"


def test_sign_out_only_closes_the_matching_grant(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    a, b = _create(url), _create(url)
    for server in (a, b):
        asyncio.run(_sign_in(server, oauth_server))
    first, second = _kwargs(a), _kwargs(b)
    try:
        for oauth in (first, second):
            assert "test-user" in mcp_client.call_tool_sync(
                url, None, "whoami", {}, timeout = 15, use_oauth = True, scope = "chat", **oauth
            )
        key = mcp_client._session_key(url, None, "chat", second)
        kept = mcp_client._mcp_sessions[key]
        generation = mcp_client._mcp_close_generation
        before = [generation(url, None, item["oauth_session"]) for item in (first, second)]
        asyncio.run(routes.sign_out_mcp_server(a, current_subject = "u"))
        assert mcp_client._mcp_sessions[key] is kept and not kept.closed.is_set()
        assert generation(url, None, first["oauth_session"]) != before[0]
        assert generation(url, None, second["oauth_session"]) == before[1]
    finally:
        mcp_client.close_mcp_sessions(url)


def test_cancel_after_commit_keeps_selected_grant(studio, oauth_server, monkeypatch):
    import threading

    url = f"{oauth_server}/mcp"
    server = _create(url)
    asyncio.run(_sign_in(server, oauth_server))
    old = _kwargs(server)
    entered, resume = threading.Event(), threading.Event()

    def hold_cleanup(*args, **kwargs):
        entered.set()
        resume.wait(10)

    monkeypatch.setattr(routes, "close_mcp_sessions", hold_cleanup)

    async def switch():
        flow = await _start(server, fresh = True)
        live = mcp_connectors.get_flow(flow["flow_id"])
        mcp_connectors.complete_callback(
            live, await asyncio.to_thread(_approve, flow["authorization_url"], oauth_server)
        )
        try:
            assert await asyncio.to_thread(entered.wait, 10)
            assert _kwargs(server)["oauth_session"] != old["oauth_session"]
            await routes.cancel_oauth_flow(live.id, current_subject = "u")
        finally:
            resume.set()
        await asyncio.wait_for(live.task, 10)
        assert live.status == "connected"
        assert await mcp_client.oauth_sign_in_state(url, **old) == "signed_out"

    asyncio.run(switch())
    assert "test-user" in _chat(server, "whoami")


def test_oauth_edit_is_committed_only_on_success(provider_api):
    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    old = mcp_servers_db.get_server(server)

    async def replace_client(approve):
        payload = McpOAuthStart(
            callback_url = CALLBACK,
            edits = McpServerUpdate(oauth_client_id = "another", oauth_client_secret = "test-secret"),
        )
        flow = await routes.start_oauth_sign_in(server, payload, current_subject = "u")
        live = mcp_connectors.get_flow(flow["flow_id"])
        assert mcp_servers_db.get_server(server) == old
        assert flow["status"] == "waiting"
        if approve:
            query = parse_qs(urlsplit(flow["authorization_url"]).query)
            mcp_connectors.complete_callback(
                live, {"code": "authorized", "state": query["state"][0]}
            )
            await asyncio.wait_for(live.task, 10)
            assert live.status == "connected", live.error
        else:
            mcp_connectors.cancel_flow(live)

    asyncio.run(replace_client(False))
    assert mcp_servers_db.get_server(server) == old
    assert _states()[server] == "signed_in"
    asyncio.run(replace_client(True))
    new = mcp_servers_db.get_server(server)
    assert new["oauth_client_id"] == "another" and new["oauth_session"] != old["oauth_session"]
    assert _states()[server] == "signed_in"


def test_codex_oauth_overrides_reach_consent(studio, oauth_server, tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)

    registered = []
    register = oauth2.create_client_registration_request

    def capture_registration(*args, **kwargs):
        request = register(*args, **kwargs)
        registered.append(json.loads(request.content).get("scope"))
        return request

    monkeypatch.setattr(oauth2, "create_client_registration_request", capture_registration)
    monkeypatch.setattr(oauth2, "get_client_metadata_scopes", lambda *args: "server.read")

    def scan(scope, resource):
        (tmp_path / "config.toml").write_text(
            f'[mcp_servers.ledger]\nurl="{oauth_server}/mcp"\n'
            f'scopes=["{scope}"]\noauth_resource="{resource}"\n'
        )
        rows = routes.scan_local_servers(current_subject = "u")["servers"]
        return next(row["revision"] for row in rows if row["name"] == "ledger")

    resource = "https://ledger.example"
    first = scan("ledger.write", resource)
    other = scan("ledger.read", resource + "/other")
    revision = scan("ledger.read", resource)
    assert revision not in (first, other)

    async def bring():
        payload = routes.McpLocalImportRequest(names = ["ledger"], source = "codex", revision = revision)
        result = await routes.import_local_mcp_servers(payload, current_subject = "u")
        server = result.created[0].id
        flow = await _start(server)
        params = parse_qs(urlsplit(flow["authorization_url"]).query)
        assert params["scope"] == ["ledger.read"] and params["resource"] == [resource]
        assert registered == ["ledger.read"]
        assert (await _finish(flow, oauth_server)).status == "connected"
        return server

    server = asyncio.run(bring())
    _update(server, url = "https://example.org/mcp")
    assert not {"oauth_scopes", "oauth_resource"}.intersection(_kwargs(server))


def test_local_discovery_scope_isolation_and_changed_entry(studio, tmp_path, monkeypatch):
    from core.inference import mcp_local_configs

    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    (tmp_path / ".codex").mkdir()
    (tmp_path / ".codex/config.toml").write_text(
        '[mcp_servers.bad]\nurl="https://bad.invalid"\nenv_http_headers=["X-Test"]\n'
        '[mcp_servers.good]\nurl="https://example.invalid"\n'
        'enabled_tools=["read","write"]\ndisabled_tools=["write"]\n'
    )
    path = tmp_path / ".claude.json"

    def change(url):
        app = {"url": url, "headers": {"X-Team": "North"}, "oauth": {"clientId": "my-client"}}
        path.write_text(json.dumps({"projects": {"/private/one": {"mcpServers": {"app": app}}}}))

    change("https://one.invalid")
    scan = routes.scan_local_servers(current_subject = "u")
    assert len(scan["warnings"]) == 1 and len(scan["servers"]) == 2
    assert "/private" not in json.dumps(scan)
    local = next(row for row in scan["servers"] if row["name"] == "app")
    assert local["auth"] == "oauth" and local["client_id"] == "my-client"
    assert local["project"].startswith("one")

    def bring(item):
        payload = routes.McpLocalImportRequest(
            names = [item["name"]],
            source = item["source"],
            revision = item["revision"],
        )
        return asyncio.run(routes.import_local_mcp_servers(payload, current_subject = "u"))

    change("https://two.invalid")
    with pytest.raises(HTTPException) as stale:
        bring(local)
    assert stale.value.status_code == 409 and not mcp_servers_db.list_servers()
    good = next(row for row in scan["servers"] if row["name"] == "good")
    row = mcp_servers_db.get_server(bring(good).created[0].id)
    assert mcp_client.tool_enabled(row, "read")
    assert not mcp_client.tool_enabled(row, "write")
    assert not mcp_client.tool_enabled(row, "new_tool")
    mcp_client.cache_tools(row["id"], [{"name": t} for t in ("new_tool", "read", "write")])
    assert tools_module._catalog_tools(row) == [{"name": "read"}]


def test_claude_projects_can_share_a_name_and_oauth_endpoint(studio, tmp_path, monkeypatch):
    from core.inference import mcp_local_configs

    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    shared = {"mcpServers": {"tracker": {"url": "https://tracker.invalid/mcp"}}}
    (tmp_path / ".claude.json").write_text(
        json.dumps(
            {
                **shared,
                "projects": {"/work/team": shared, "/personal/team": shared},
            }
        )
    )

    def scan():
        return routes.scan_local_servers(current_subject = "u")["servers"]

    cards = scan()
    assert len(cards) == 3 and len({c["source"] for c in cards}) == 3
    for card in cards:
        payload = routes.McpLocalImportRequest(
            source = card["source"], names = ["tracker"], revisions = {"tracker": card["revision"]}
        )
        row = asyncio.run(routes.import_local_mcp_servers(payload, current_subject = "u")).created[0]
        assert row.is_enabled == (card["project"] is None)
        assert card["source"] not in {c["source"] for c in scan()}
    assert len({r["display_name"] for r in mcp_servers_db.list_servers()}) == 3
    assert not scan()


@pytest.mark.parametrize(
    "present, found",
    [
        (["data"], "data"),
        (["package"], "package"),
        (["store-data"], "store-data"),
        (["store-package"], "store-package"),
        (["roaming"], "roaming"),
        (["package", "roaming"], "package"),
        (["data", "package", "roaming"], "data"),
        (["store-data", "store-package", "roaming"], "store-data"),
        (["store-data", "package"], "store-data"),
        (["empty data", "package", "roaming"], None),
        (["empty data", "store-data"], "store-data"),
        (["empty package", "roaming"], "roaming"),
        ([], None),
    ],
)
def test_claude_desktop_servers_are_found_in_every_windows_install(
    tmp_path, monkeypatch, present, found
):
    from core.inference import mcp_local_configs

    folders = {
        "data": tmp_path / "Local/Claude-Data/Claude_pzs8sxrjxfjjc",
        "package": tmp_path / "Local/Packages/Claude_pzs8sxrjxfjjc/LocalCache/Roaming/Claude",
        "store-data": tmp_path / "Local/Claude-Data/AnthropicPBC.Claude_fnn82j28hfe8t",
        "store-package": tmp_path
        / "Local/Packages/AnthropicPBC.Claude_fnn82j28hfe8t/LocalCache/Roaming/Claude",
        "roaming": tmp_path / "Roaming/Claude",
    }
    monkeypatch.setattr(mcp_local_configs.sys, "platform", "win32")
    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    for name in present:
        folders[name.removeprefix("empty ")].mkdir(parents = True)
        if name.startswith("empty "):
            continue
        (folders[name] / "claude_desktop_config.json").write_text(
            json.dumps({"mcpServers": {name: {"url": f"https://{name}.example/mcp"}}})
        )
    warnings = []
    text = mcp_local_configs.read_sources(warnings).get("claude-desktop")
    assert (list(json.loads(text)["mcpServers"]) if text else []) == ([found] if found else [])
    assert not warnings


def test_local_profiles_auth_and_mid_probe_change(studio, tmp_path, monkeypatch):
    from core.inference import mcp_local_configs

    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "profile"))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setenv("WORK_TOKEN", "first-token")
    monkeypatch.delenv("UNAVAILABLE_SECRET", raising = False)
    for folder in ("profile", "claude", ".cursor"):
        (tmp_path / folder).mkdir()
    (tmp_path / "profile/config.toml").write_text(
        '[mcp_servers.active]\nurl="https://one.invalid/mcp"\nbearer_token_env_var="WORK_TOKEN"\n'
        '[mcp_servers.broken]\nurl="https://two.invalid"\nenabled="false"\n'
    )
    (tmp_path / ".cursor/mcp.json").write_text(
        '\ufeff{ // comments\n"mcpServers":{"bad":{"url":"typo"},"good":{"url":"https://one.invalid"},},}'
    )
    (tmp_path / "claude/.claude.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "team": {"url": "https://MCP.SLACK.COM:443/mcp/"},
                    "other": {"url": "https://mcp.slack.com/mcp?team=custom"},
                    "registered": {
                        "url": "https://client.invalid",
                        "oauth": {"clientId": "demo", "clientSecret": "${env:UNAVAILABLE_SECRET}"},
                    },
                }
            }
        )
    )
    scan = routes.scan_local_servers(current_subject = "u")
    cards = {card["name"]: card for card in scan["servers"]}
    assert len(scan["warnings"]) == 2 and "first-token" not in json.dumps(scan)
    assert set(cards) == {"active", "team", "other", "registered", "good"}
    assert cards["team"]["connector_id"] == "slack"
    assert cards["other"]["connector_id"] is None
    assert cards["registered"]["client_id"] == "demo" and cards["registered"]["needs_secret"]

    def connect(card):
        payload = routes.McpLocalImportRequest(
            source = card["source"], names = [card["name"]], revision = card["revision"]
        )
        return asyncio.run(routes.import_local_mcp_servers(payload, current_subject = "u"))

    async def rotating(*args):
        monkeypatch.setenv("WORK_TOKEN", "different-token")
        return routes.McpServerProbeResult(ok = True)

    monkeypatch.setattr(routes, "_test_server", rotating)
    with pytest.raises(HTTPException) as changed:
        connect(cards["active"])
    assert changed.value.status_code == 409 and not mcp_servers_db.list_servers()
    saved = connect(cards["team"]).created[0]
    assert saved.connector_id == "slack" and saved.url == "https://mcp.slack.com/mcp"


def test_local_batch_requires_current_revisions_before_any_probe(studio, tmp_path, monkeypatch):
    from core.inference import mcp_local_configs

    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    monkeypatch.setenv("WORK_TOKEN", "first")
    path = tmp_path / ".cursor/mcp.json"
    path.parent.mkdir()
    servers = {
        name: {
            "url": f"https://{name}.example/mcp",
            "headers": {"Authorization": "${WORK_TOKEN}"},
        }
        for name in ("left", "right")
    }
    path.write_text(json.dumps({"mcpServers": servers}))

    def scan():
        return {
            card["name"]: card["revision"]
            for card in routes.scan_local_servers(current_subject = "u")["servers"]
            if card["source"] == "cursor"
        }

    def bring(**fields):
        request = routes.McpLocalImportRequest(source = "cursor", names = ["left", "right"], **fields)
        return asyncio.run(routes.import_local_mcp_servers(request, current_subject = "u"))

    probes = []

    async def probe(url, *_):
        probes.append(url)
        return routes.McpServerProbeResult(ok = len(probes) == 1, error = "token rejected")

    monkeypatch.setattr(routes, "_test_server", probe)
    original = scan()
    assert original == scan()
    monkeypatch.setenv("WORK_TOKEN", "other")
    current = scan()
    assert original != current
    for revisions in (None, {"left": current["left"]}, original):
        with pytest.raises(HTTPException) as stale:
            bring(revisions = revisions)
        assert stale.value.status_code == 409
    assert not probes
    assert bring(revisions = current).errors == ["token rejected"]
    assert len(probes) == 2 and not mcp_servers_db.list_servers()
    path.write_text(path.read_text().replace("left.example", "next.example"))
    updated = scan()
    assert updated["left"] != current["left"] and updated["right"] == current["right"]


def test_mcp_approvals_follow_one_grant(studio):
    server = _create("https://acme.example/mcp")
    name = f"mcp__{server}__whoami"
    mcp_servers_db.update_server(server, {"oauth_session": "first"})

    def pending():
        aid = tool_approvals.new_approval_id()
        slot = tool_approvals.begin_tool_decision("chat", aid)
        identity = tool_approvals.bind_mcp_approval(slot, name)
        return aid, slot, identity

    aid, slot, first = pending()
    mcp_servers_db.update_server(server, {"display_name": "Renamed"})
    assert tool_approvals.resolve_tool_decision(aid, "allow", session_id = "chat")
    assert tool_approvals.wait_tool_decision(slot, aid) == "allow"

    aid, slot, _ = pending()
    mcp_servers_db.update_server(server, {"oauth_session": "second"})
    assert not tool_approvals.resolve_tool_decision(aid, "allow", session_id = "chat")
    assert tool_approvals.wait_tool_decision(slot, aid) == "deny"
    assert tool_approvals.decision_reason(slot) == tool_approvals.DECISION_CONNECTION_CHANGED
    assert "cancelled" in tools_module.execute_tool(name, {}, mcp_approval = first)

    aid, slot, _ = pending()
    mcp_servers_db.delete_server(server)
    assert tool_approvals.wait_tool_decision(slot, aid, timeout = 2) == "deny"
    assert not tool_approvals.tool_decision_is_pending(aid)


def test_local_token_update_pins_both_sides_and_preserves_tool_policy(
    studio, tmp_path, monkeypatch
):
    from core.inference import mcp_local_configs

    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    source = tmp_path / ".cursor/mcp.json"
    source.parent.mkdir()
    url = "https://team.example/mcp"

    def write(token, **headers):
        spec = {"url": url, "headers": {"Authorization": token, **headers}}
        source.write_text(json.dumps({"mcpServers": {"Team": spec}}))

    def scan():
        return [
            s for s in routes.list_local_mcp_servers(current_subject = "u") if s["name"] == "Team"
        ]

    def request():
        (card,) = scan()
        assert "new-token" not in json.dumps(card)
        return routes.McpLocalTokenUpdate(
            source = card["source"],
            names = ["Team"],
            revision = card["revision"],
            replacement = card["replacement"],
        )

    def update(payload, **kwargs):
        return asyncio.run(routes.replace_local_token(payload, current_subject = "u", **kwargs))

    mcp_servers_db.create_server(
        id = "team",
        display_name = "Team",
        url = url,
        is_enabled = False,
        headers_json = json.dumps({"authorization": "first-token"}),
        disabled_tools_json = '["write"]',
    )
    write("first-token")
    assert not scan()
    write("new-token", Workspace = "different")
    assert not scan()
    write("new-token")
    selected = request()
    with pytest.raises(HTTPException) as denied:
        update(selected, via_api_key = True)
    assert denied.value.status_code == 403
    write("different")
    with pytest.raises(HTTPException) as changed:
        update(selected)
    assert changed.value.status_code == 409
    write("new-token")

    async def probe(*args):
        if edit_during_probe:
            mcp_servers_db.update_server("team", {"disabled_tools_json": '["write", "delete"]'})
        return routes.McpServerProbeResult(ok = valid)

    monkeypatch.setattr(routes, "_test_server", probe)
    valid = False
    edit_during_probe = False
    with pytest.raises(HTTPException) as invalid:
        update(selected)
    assert invalid.value.status_code == 400
    valid = edit_during_probe = True
    with pytest.raises(HTTPException) as stale:
        update(selected)
    assert stale.value.status_code == 409
    assert "first-token" in mcp_servers_db.get_server("team")["headers_json"]
    edit_during_probe = False
    assert update(request()).id == "team"
    (row,) = mcp_servers_db.list_servers()
    assert "new-token" in row["headers_json"] and not row["is_enabled"]
    assert json.loads(row["disabled_tools_json"]) == ["write", "delete"]
    assert not scan()


def test_local_provider_matches_previously_saved_endpoint(studio, tmp_path, monkeypatch):
    from core.inference import mcp_local_configs

    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    url = "https://api.githubcopilot.com/mcp"
    headers = {"Authorization": "Bearer work"}
    path = tmp_path / ".cursor/mcp.json"
    path.parent.mkdir()
    entries = {
        "work": {"url": url, "headers": headers},
        "personal": {"url": url, "headers": {"Authorization": "Bearer personal"}},
        "custom": {"url": url + "?team=one", "headers": headers},
    }
    path.write_text(json.dumps({"mcpServers": entries}))

    def scan():
        return {
            card["name"]: card["revision"]
            for card in routes.list_local_mcp_servers(current_subject = "u")
            if card["source"] == "cursor"
        }

    revision = scan()["work"]
    _add(display_name = "work", url = url, headers = headers)
    assert set(scan()) == {"personal", "custom"}

    async def probe(*args):
        return routes.McpServerProbeResult(ok = True)

    monkeypatch.setattr(routes, "_test_server", probe)
    payload = routes.McpLocalImportRequest(source = "cursor", names = ["work"], revision = revision)
    result = asyncio.run(routes.import_local_mcp_servers(payload, current_subject = "u"))
    assert result.skipped == ["work"] and not result.created
    assert len(mcp_servers_db.list_servers()) == 1

    entries["work"]["headers"] = {"Authorization": "Bearer rotated"}
    path.write_text(json.dumps({"mcpServers": entries}))
    cards = routes.list_local_mcp_servers(current_subject = "u")
    assert next(item for item in cards if item["name"] == "work")["replacement"]


def test_local_one_string_command_saved_whole_is_not_offered_again(studio, tmp_path, monkeypatch):
    from core.inference import mcp_local_configs

    monkeypatch.setattr(mcp_local_configs.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(routes, "stdio_mcp_enabled", lambda: True)
    command = "npx @playwright/mcp@latest"
    path = tmp_path / ".cursor/mcp.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"mcpServers": {"playwright": {"command": command}}}))

    def scan():
        cards = routes.list_local_mcp_servers(current_subject = "u")
        return [card for card in cards if card["source"] == "cursor"]

    [card] = scan()
    url = mcp_client.join_stdio_command([command])
    mcp_servers_db.create_server(id = "p", display_name = "playwright", url = url)
    assert not scan()
    payload = routes.McpLocalImportRequest(
        source = "cursor", names = ["playwright"], revision = card["revision"]
    )
    result = asyncio.run(routes.import_local_mcp_servers(payload, current_subject = "u"))
    assert result.skipped == ["playwright"] and not result.created
    assert len(mcp_servers_db.list_servers()) == 1


def test_resource_only_server_counts_its_reader_as_a_chat_tool(studio):
    server_id = _create("https://server.example/mcp")
    catalog = mcp_client.McpToolList()
    catalog.resources = [{"uri": "notes://one", "name": "Notes"}]
    mcp_client.cache_tools(server_id, catalog)
    assert _update(server_id, disabled_tools = ["read_resource"]).all_chat_tools_off
    assert not _update(server_id, disabled_tools = []).all_chat_tools_off
