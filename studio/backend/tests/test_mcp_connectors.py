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

    group = mcp_connectors._ExceptionGroup("tasks", [ValueError("token exchange failed")])
    monkeypatch.delattr(builtins, "BaseExceptionGroup")
    error = ValueError("discovery failed")
    assert mcp_connectors._innermost(error) is error
    assert str(mcp_connectors._innermost(group)) == "token exchange failed"


def test_web_rows_do_not_wait_minutes_for_a_browser():
    assert mcp_client.probe_timeout("https://x/mcp", True, "web") < 30
    assert mcp_client.probe_timeout("https://x/mcp", True, None) > 300


def test_unknown_connector_is_refused(studio):
    with pytest.raises(HTTPException) as caught:
        _add(display_name = "x", url = "https://x.example/mcp", connector_id = "nope")
    assert caught.value.status_code == 400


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
    from models.mcp_servers import McpWorkspaceClientUpdate

    rows = [_google_row(), _google_row("google-docs")]
    for row in rows:
        mcp_servers_db.update_server(row.id, {"oauth_session": "previous-" + row.id})
        mcp_client.cache_tools(row.id, [{"name": "old"}])
    change = McpWorkspaceClientUpdate(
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
        assert "Sign in to this connector first" in result
    assert time.monotonic() - started < 20
    assert _states() == {server_id: "signed_out"}
    assert advertised() == []
    assert asyncio.run(_sign_in(server_id, oauth_server)).status == "connected"


def _slack_app(monkeypatch, base, permissions):
    url = f"{base}/mcp"
    entry = replace(mcp_connectors.get_connector("slack"), url = url)
    monkeypatch.setitem(mcp_connectors._BY_ID, "slack", entry)
    monkeypatch.setattr(mcp_connectors, "_SLACK_OAUTH", {
        "issuer": base,
        "authorization_endpoint": f"{base}/authorize",
        "token_endpoint": f"{base}/token",
        "token_endpoint_auth_methods_supported": ["client_secret_post"],
    })
    client = httpx.post(
        f"{base}/register",
        json = {
            "client_name": "Studio",
            "redirect_uris": [CALLBACK],
            "scope": " ".join(permissions),
            "grant_types": ["authorization_code", "refresh_token"],
            "token_endpoint_auth_method": "client_secret_post",
        },
    ).raise_for_status().json()
    return url, client["client_id"], client["client_secret"]


@pytest.mark.parametrize("managed", [False, True])
def test_slack_consent_and_tools(studio, slack_server, monkeypatch, managed):
    public = {"search:read.public", "channels:read", "channels:history"}
    expanded = public | {
        "files:write", "groups:read", "groups:history", "search:read.private",
        "im:read", "im:history", "search:read.im", "mpim:read", "mpim:history", "search:read.mpim",
    }
    url, client_id, secret = _slack_app(monkeypatch, slack_server, expanded | {"chat:write"})
    personal = {}
    if managed:
        monkeypatch.setenv("UNSLOTH_SLACK_MCP_CLIENT_ID", client_id)
        monkeypatch.setenv("UNSLOTH_SLACK_MCP_CLIENT_SECRET", secret)
    else:
        personal = {"oauth_client_id": client_id, "oauth_client_secret": secret}
    row = _add(display_name = "Slack", url = url, use_oauth = True, oauth_flow = "web",
               connector_id = "slack", **personal)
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
        return mcp_client.call_tool_sync(url, None, name, {}, use_oauth = True,
                                        timeout = 10, **_kwargs(row.id))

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
        "channels:read", "channels:history", "search:read.public", "files:write",
        "im:read", "im:history", "search:read.im", "mpim:read", "mpim:history", "search:read.mpim",
    }
    assert mcp_connectors.slack_grant_matches(",".join(kwargs["oauth_scopes"]), kwargs["oauth_scopes"])
    assert not mcp_connectors.slack_grant_matches("chat:write", kwargs["oauth_scopes"])
    row = _update(server_id, slack_permissions = ["private"])
    assert row.slack_permissions == ["private"]
    assert set(_kwargs(server_id)["oauth_scopes"]) == {
        "channels:read", "channels:history", "search:read.public",
        "groups:read", "groups:history", "search:read.private",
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
    server = _create(entry.url, connector_id = "slack", oauth_client_id = "app", oauth_client_secret = "test")
    kwargs = _kwargs(server)
    _fake_client(monkeypatch, ["slack_read_channel", "slack_send_message"])

    async def run():
        auth = mcp_client._oauth(entry.url, **kwargs)
        await auth.token_storage_adapter.set_tokens(OAuthToken(
            access_token = "test", token_type = "Bearer",
            scope = " ".join([*kwargs["oauth_scopes"], "im:history"]),
        ))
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
    if "dropbox" in flow["authorization_url"]:
        assert query["token_access_type"] == ["offline"]
        assert str(request.url) == "https://api.dropboxapi.com/oauth2/token"
    else:
        assert request.url.host == "login.microsoftonline.com"
    return query


def _provider_row(key, **extra):
    return _create(mcp_connectors.get_connector(key).url, connector_id = key,
                   oauth_client_id = "test-client", oauth_client_secret = "test-secret", **extra)


def _chat(server_id, name, /, **args):
    return tools_module.execute_tool(f"mcp__{server_id}__{name}", args, timeout = 15)


def test_microsoft_apps_execute_chat_tools_independently(provider_api):
    def connect(service):
        server = _provider_row("microsoft-" + service)
        asyncio.run(_provider_login(server, provider_api))
        return server

    mail = connect("mail")
    assert "Agenda" in _chat(mail, "list_mail", unread_only = True)
    assert "Quarterly report" in _chat(mail, "read_mail", message_id = "abc")
    calendar = connect("calendar")
    assert "Agenda" in _chat(calendar, "list_events", start = "2026-01-01T00:00Z", end = "2026-01-02T00:00Z")
    sites = connect("sharepoint")
    assert "Research" in _chat(sites, "search_sites", query = "test")
    assert "Documents" in _chat(sites, "list_libraries", site_id = "abc")
    assert "abc" in _chat(sites, "list_files", drive_id = "drive")
    assert "Budget.xlsx" in _chat(sites, "search_files", drive_id = "drive", query = "Budget")
    assert "Budget: 123" in _chat(sites, "read_file", drive_id = "drive", item_id = "abc")
    files = connect("files")
    assert "abc" in _chat(files, "search_files", query = "Budget")
    assert "Budget.xlsx" in _chat(files, "list_files")
    assert "Budget: 123" in _chat(files, "read_file", item_id = "abc")
    teams = connect("teams")
    assert "abc" in _chat(teams, "list_chats")
    assert "Design" in _chat(teams, "list_teams")
    assert "General" in _chat(teams, "list_channels", team_id = "abc")
    assert "Planning" in _chat(teams, "read_messages", chat_id = "abc")
    assert "Planning" in _chat(teams, "read_messages", team_id = "abc", channel_id = "abc")
    before = len(provider_api.requests)
    assert "Error" in _chat(files, "read_file", item_id = "../messages")

    def fields(row):
        tool = next(t for t in mcp_client.get_cached_tools(row) if t["name"] == "list_files")
        return tool.get("inputSchema") or tool["input_schema"]

    assert "drive_id" not in fields(files)["properties"]
    assert "drive_id" in fields(sites)["required"]
    assert "drive_id" in _chat(sites, "list_files")
    assert len(provider_api.requests) == before


def test_dropbox_chat_refresh_and_sign_out(provider_api):
    server = _provider_row("dropbox")
    asyncio.run(_provider_login(server, provider_api))
    assert "report.txt" in _chat(server, "list_files")
    assert "report.txt" in _chat(server, "search_files", query = "report")
    provider_api.reject_once = True
    assert "Notes from Dropbox" in _chat(server, "read_file", path = "/report.txt")
    assert provider_api.requests[-1].headers["authorization"] == "Bearer rotated"
    assert json.loads(provider_api.requests[-1].headers["Dropbox-API-Arg"]) == {"path": "/report.txt"}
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
    row = _add(display_name = "GitHub", url = entry.url, connector_id = entry.id,
               headers = {"Authorization": "Bearer test-pat"})
    assert "test-pat" not in row.model_dump_json()
    assert row.headers == {"Authorization": ""}


@pytest.mark.parametrize("flags,enabled", [(0, False), (1 << 18, True), (1 << 19, True), (1 << 17, False)])
def test_discord_detects_message_content_intent(provider_api, flags, enabled):
    provider_api.discord_flags = flags
    tools = asyncio.run(mcp_client.list_tools_async(
        mcp_connectors.DISCORD_URL, {"Authorization": "Bot test-bot"},
    ))
    assert tools.discord_app["message_content"] is enabled


def test_discord_bot_chat_and_access(provider_api):
    url = mcp_connectors.DISCORD_URL
    with pytest.raises(ValueError):
        asyncio.run(mcp_client.list_tools_async(url, {"Authorization": "Bot wrong"}))
    row = _add(display_name = "Discord", url = url, connector_id = "discord",
               headers = {"Authorization": "Bot test-bot"})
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


def test_microsoft_credentials_are_bound_to_the_registered_app(provider_api, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MICROSOFT_MCP_CLIENT_ID", "managed")
    monkeypatch.setenv("UNSLOTH_MICROSOFT_MCP_CLIENT_SECRET", "test-secret")
    monkeypatch.setenv("UNSLOTH_MICROSOFT_TENANT_ID", "org.example")
    url = mcp_connectors.get_connector("microsoft-calendar").url
    assert "test-secret" not in json.dumps(mcp_connectors.catalog())
    custom = _create(url)
    assert "oauth_client_secret" not in _kwargs(custom)
    with pytest.raises(HTTPException):
        _create(url, connector_id = "microsoft-mail")
    managed = _create(url, connector_id = "microsoft-calendar")
    query = asyncio.run(_provider_login(managed, provider_api))
    assert query["client_id"] == ["managed"]
    assert provider_api.requests[0].url.path == "/org.example/oauth2/v2.0/authorize"
    assert query["scope"] == ["offline_access User.Read Calendars.ReadBasic"]
    assert _states()[managed] == "signed_in"
    _update(managed, url = "https://example.com/mcp")
    assert _states()[managed] == "signed_out"
    assert "oauth_client_secret" not in _kwargs(managed)


@pytest.mark.parametrize("provider", ["microsoft-mail", "dropbox"])
def test_provider_refused_permissions_and_revoked_access(provider_api, provider):
    server = _provider_row(provider)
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
    cells = '<c r="A1" t="s"><v>0</v></c><c r="B1"><v>42</v></c>'
    sheet = preview({
        "xl/sharedStrings.xml": "<sst><si><t>Revenue</t></si></sst>",
        "xl/worksheets/sheet1.xml": f"<worksheet><row>{cells}</row></worksheet>",
    })
    assert "A1 Revenue" in sheet and "B1 42" in sheet
    assert asyncio.run(extract(b"x" * 17000, 0))["next_offset"] == 16000
    assert asyncio.run(extract(b"hello", 2)) == {"text": "llo", "next_offset": None}
    with pytest.raises(ValueError):
        asyncio.run(extract(b"\x00", 0))


def test_microsoft_workspace_shared_client_and_independent_apps(provider_api):
    from io import BytesIO
    from zipfile import ZipFile
    from models.mcp_servers import McpWorkspaceClientUpdate

    expected = {
        "mail": ("Mail.Read", {"list_mail", "read_mail"}),
        "calendar": ("Calendars.ReadBasic", {"list_events"}),
        "files": ("Files.Read", {"list_files", "search_files", "read_file"}),
        "excel": ("Files.Read", {"search_workbooks", "read_workbook"}),
        "teams": ("Chat.Read", {"list_chats", "list_teams", "list_channels", "read_messages"}),
        "sharepoint": ("Sites.Read.All", {"search_sites", "list_libraries", "list_files", "search_files", "read_file"}),
    }
    google = _create(mcp_connectors.get_connector("gmail").url, connector_id = "gmail",
                     oauth_client_id = "test-client", oauth_client_secret = "different")
    ids = {}
    apps = [c for c in mcp_connectors.catalog() if c["category"] == "microsoft"]
    assert len(apps) == len(expected)
    for entry in apps:
        service = entry["id"].removeprefix("microsoft-")
        scope, names = expected[service]
        row = _create(
            entry["url"], connector_id = entry["id"], oauth_client_id = "test-client",
            oauth_client_secret = None if ids else "test-secret",
        )
        ids[service] = row
        assert _kwargs(row)["oauth_client_secret"] == "test-secret"
        query = asyncio.run(_provider_login(row, provider_api))
        assert scope in query["scope"][0].split()
        assert {t["name"] for t in mcp_client.get_cached_tools(row)} == names

    assert len({_kwargs(row)["oauth_session"] for row in ids.values()}) == len(ids)
    workbooks = _chat(ids["excel"], "search_workbooks")
    assert "Budget.xlsx" in workbooks and "notes.txt" not in workbooks
    assert "Select an XLSX workbook" in _chat(ids["excel"], "read_workbook", item_id = "abc")
    with BytesIO() as data:
        with ZipFile(data, "w") as archive:
            archive.writestr("xl/worksheets/sheet1.xml", '<worksheet><c r="A1"><v>123</v></c></worksheet>')
        provider_api.download = data.getvalue()
    assert "A1 123" in _chat(ids["excel"], "read_workbook", item_id = "abc")
    _update(ids["mail"], is_enabled = False)
    active = {s["id"] for s in tools_module._enabled_mcp_servers(mcp_servers_db.list_servers())}
    assert ids["mail"] not in active and ids["calendar"] in active
    _update(ids["mail"], is_enabled = True)
    assert "Agenda" in _chat(ids["mail"], "list_mail")
    asyncio.run(routes.sign_out_mcp_server(ids["mail"], current_subject = "u"))
    assert _states()[ids["mail"]] == "signed_out"
    assert all(_states()[row] == "signed_in" for app, row in ids.items() if app != "mail")
    assert "Agenda" in _chat(ids["calendar"], "list_events", start = "2026-01-01T00:00Z", end = "2026-01-02T00:00Z")

    update = McpWorkspaceClientUpdate(previous_client_id = "test-client", client_id = "new", client_secret = "changed")
    with pytest.raises(HTTPException):
        asyncio.run(routes.replace_microsoft_client(update, current_subject = "u", via_api_key = True))
    asyncio.run(routes.replace_microsoft_client(update, current_subject = "u"))
    assert _kwargs(google)["oauth_client_secret"] == "different"
    states = _states()
    for row in ids.values():
        assert _kwargs(row)["oauth_client_id"] == "new"
        assert states[row] == "signed_out" and mcp_client.get_cached_tools(row) is None


@pytest.mark.parametrize("managed", [False, True])
def test_dropbox_no_redirect_pkce_and_refresh(provider_api, monkeypatch, managed):
    import base64
    import hashlib
    from models.mcp_servers import McpDropboxCode

    monkeypatch.delenv("UNSLOTH_DROPBOX_MCP_CLIENT_SECRET", raising = False)
    monkeypatch.delenv("UNSLOTH_DROPBOX_MCP_CLIENT_ID", raising = False)
    if managed:
        monkeypatch.setenv("UNSLOTH_DROPBOX_MCP_CLIENT_ID", "dropbox-public")
    monkeypatch.setenv("UNSLOTH_DROPBOX_MCP_REDIRECT_URI", "https://other.example/api/mcp/servers/oauth/callback")
    entry = next(c for c in mcp_connectors.catalog() if c["id"] == "dropbox")
    assert entry["needs_client"] is not managed
    server = _create(entry["url"], connector_id = "dropbox", oauth_client_id = None if managed else "dropbox-public")

    async def exercise():
        flow = await _start(server)
        assert flow["status"] == "waiting" and flow["dropbox_code_required"]
        query = parse_qs(urlsplit(flow["authorization_url"]).query)
        assert query["client_id"] == ["dropbox-public"]
        assert query["code_challenge_method"] == ["S256"]
        assert query["token_access_type"] == ["offline"]
        assert set(query["scope"][0].split()) == {"account_info.read", "files.metadata.read", "files.content.read"}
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
            await routes.submit_dropbox_code(key, McpDropboxCode(code = "https://example.com"), current_subject = "u")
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
        await routes.submit_dropbox_code(key, McpDropboxCode(code = "invalid-code"), current_subject = "u")
        flow = mcp_connectors.get_flow(key)
        await asyncio.wait_for(flow.task, 10)
        assert flow.status == "failed" and "invalid-code" not in flow.error
        pending = await _start(server)
        await routes.cancel_oauth_flow(pending["flow_id"], current_subject = "u")
        with pytest.raises(HTTPException) as error:
            await routes.submit_dropbox_code(pending["flow_id"], McpDropboxCode(code = "late"), current_subject = "u")
        assert error.value.status_code == 409

    asyncio.run(retry())


@pytest.mark.parametrize("tenant", ["common", "consumers"])
def test_personal_microsoft_device_access(provider_api, monkeypatch, tenant):
    monkeypatch.setenv("UNSLOTH_MICROSOFT_TENANT_ID", tenant)
    monkeypatch.setenv("UNSLOTH_MICROSOFT_MCP_CLIENT_ID", "ms-public")
    monkeypatch.delenv("UNSLOTH_MICROSOFT_MCP_CLIENT_SECRET", raising = False)
    provider_api.device_errors = []
    apps = {c["id"]: c for c in mcp_connectors.catalog() if c["category"] == "microsoft"}
    assert len(apps) == (4 if tenant == "consumers" else 6)
    assert not any(app["needs_client"] for app in apps.values())

    async def connect(server):
        pending = await _start(server)
        assert pending["microsoft_user_code"] == "TESTCODE"
        live = mcp_connectors.get_flow(pending["flow_id"])
        await asyncio.wait_for(live.task, 10)
        assert live.status == "connected", live.error

    rows = {}
    for service in ("mail", "calendar", "files", "excel"):
        entry = apps["microsoft-" + service]
        rows[service] = _create(entry["url"], connector_id = entry["id"])
        asyncio.run(connect(rows[service]))
    assert "Agenda" in _chat(rows["mail"], "list_mail")
    assert "Agenda" in _chat(rows["calendar"], "list_events", start = "2026-01-01T00:00Z", end = "2026-01-02T00:00Z")
    provider_api.reject_once = True
    assert "Budget.xlsx" in _chat(rows["files"], "list_files")
    assert "Budget.xlsx" in _chat(rows["excel"], "search_workbooks")
    identity = [r for r in provider_api.requests if r.url.host == "login.microsoftonline.com"]
    assert sum(r.url.path.endswith("/devicecode") for r in identity) == 4
    assert sum(r.url.path.endswith("/token") for r in identity) == 5  # four grants and one refresh
    assert all(r.url.path.startswith(f"/{tenant}/oauth2/v2.0/") for r in identity)
    assert all(b"client_secret" not in r.content and b"redirect_uri" not in r.content for r in identity)


@pytest.mark.parametrize("app", ["microsoft-teams", "microsoft-sharepoint"])
def test_work_only_graph_apps_respect_tenant(provider_api, monkeypatch, app):
    from core.inference.mcp_provider_auth import metadata

    url = mcp_connectors.get_connector(app).url
    monkeypatch.delenv("UNSLOTH_MICROSOFT_TENANT_ID", raising = False)
    assert urlsplit(str(metadata(url).issuer)).path == "/organizations"
    monkeypatch.setenv("UNSLOTH_MICROSOFT_TENANT_ID", "example.org")
    assert urlsplit(str(metadata(url).issuer)).path == "/example.org"
    monkeypatch.setenv("UNSLOTH_MICROSOFT_TENANT_ID", "consumers")
    assert app not in {entry["id"] for entry in mcp_connectors.catalog()}
    with pytest.raises(mcp_connectors.SignInError, match = "work or school"):
        metadata(url)
    assert not provider_api.requests


def test_microsoft_device_sign_in_without_secret_or_callback(provider_api, monkeypatch):
    from models.mcp_servers import McpWorkspaceClientUpdate

    monkeypatch.setenv("UNSLOTH_MICROSOFT_MCP_CLIENT_ID", "ms-public")
    monkeypatch.delenv("UNSLOTH_MICROSOFT_MCP_CLIENT_SECRET", raising = False)
    monkeypatch.setenv("UNSLOTH_MICROSOFT_TENANT_ID", "example.org")
    entry = next(c for c in mcp_connectors.catalog() if c["id"] == "microsoft-mail")
    assert not entry["needs_client"]
    server = _create(entry["url"], connector_id = "microsoft-mail")

    async def exercise():
        flow = await _start(server)
        assert flow["status"] == "waiting" and flow["microsoft_user_code"] == "TESTCODE"
        assert flow["authorization_url"] == "https://microsoft.com/devicelogin"
        assert "private-device-code" not in json.dumps(flow)
        assert "state" not in flow and not flow["dropbox_code_required"]
        assert provider_api.requests[0].url.path == "/example.org/oauth2/v2.0/devicecode"
        assert provider_api.scopes["login.microsoftonline.com"] == "offline_access User.Read Mail.Read"
        live = mcp_connectors.get_flow(flow["flow_id"])
        await asyncio.wait_for(live.task, 10)
        assert live.status == "connected", live.error
        assert live.public()["microsoft_user_code"] is None
        assert not provider_api.device_errors

    asyncio.run(exercise())
    provider_api.reject_once = True
    assert "Agenda" in _chat(server, "list_mail")
    assert provider_api.requests[-1].headers["authorization"] == "Bearer rotated"
    personal = _provider_row("microsoft-calendar")
    update = McpWorkspaceClientUpdate(previous_client_id = "test-client", client_id = "ms-public", client_secret = "")
    asyncio.run(routes.replace_microsoft_client(update, current_subject = "u"))
    assert not _kwargs(personal)["oauth_client_secret"]
    with pytest.raises(HTTPException):
        asyncio.run(routes.replace_google_client(update, current_subject = "u"))


@pytest.mark.parametrize("reason", ["authorization_declined", "expired_token", "cancelled"])
def test_microsoft_device_sign_in_stops(provider_api, reason):
    entry = mcp_connectors.get_connector("microsoft-teams")
    server = _create(entry.url, connector_id = entry.id, oauth_client_id = "ms-public")
    provider_api.device_errors = [reason]

    async def exercise():
        flow = await _start(server)
        live = mcp_connectors.get_flow(flow["flow_id"])
        if reason == "cancelled":
            await routes.cancel_oauth_flow(live.id, current_subject = "u")
            await asyncio.gather(live.task, return_exceptions = True)
            assert live.status == "cancelled" and len(provider_api.requests) == 1
        else:
            await asyncio.wait_for(live.task, 10)
            assert live.status == "failed"
            assert ("expired" if reason == "expired_token" else "declined") in live.error
        assert live.microsoft_user_code is None

    asyncio.run(exercise())
    assert _states()[server] == "signed_out"
