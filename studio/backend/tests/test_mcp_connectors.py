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
                display_name = "Acme",
                url = url,
                use_oauth = True,
                oauth_flow = "web",
                is_enabled = True,
                **extra,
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
            "url": gmail["url"],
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


def test_anonymous_tool_listing_never_runs_a_tool_for_consent(studio, monkeypatch):
    async def listing(**kwargs):
        return [{"name": "lookup", "annotations": {"readOnlyHint": True}}]

    monkeypatch.setattr(mcp_client, "list_tools_async", listing)
    monkeypatch.setattr(mcp_client, "_client", lambda *a, **k: pytest.fail("unexpected tool call"))
    flow = mcp_connectors.SignInFlow("s", CALLBACK, "Example")
    with pytest.raises(mcp_connectors.SignInError, match = "without asking"):
        asyncio.run(mcp_connectors._list_signed_in({"url": "https://example.com/mcp"}, flow, {}))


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


def _google_row(app = "gmail"):
    entry = mcp_connectors.get_connector(app)
    return asyncio.run(
        routes.create_mcp_server(
            McpServerCreate(
                display_name = entry.name,
                url = entry.url,
                connector_id = app,
                use_oauth = True,
                oauth_flow = "web",
                oauth_client_id = "client",
                oauth_client_secret = "secret",
            ),
            current_subject = "u",
        )
    )


@pytest.mark.parametrize("app", [c.id for c in mcp_connectors.CONNECTORS if c.category == "google"])
def test_google_final_grant_and_refresh_are_scoped(studio, monkeypatch, app):
    from mcp.client.auth import oauth2
    from contextlib import asynccontextmanager

    http = getattr(oauth2, "httpx2", None) or oauth2.httpx
    row = _google_row(app)
    assert row.is_enabled
    config = mcp_servers_db.get_server(row.id)
    kwargs = mcp_client.oauth_client_kwargs(config)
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
        assert "https://mail.google.com/" not in scopes
        assert "https://www.googleapis.com/auth/drive" not in scopes
        assert "https://www.googleapis.com/auth/calendar" not in scopes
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
            return http.Response(
                200,
                request = request,
                json = {
                    "access_token": "a",
                    "refresh_token": "r",
                    "expires_in": 3600,
                    "token_type": "Bearer",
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
        await mcp_connectors._google_sign_in(row.url, flow, kwargs)
        assert len(requests) == 1
        assert parse_qs(requests[0].content.decode())["code"] == ["test-code"]
        auth = real_oauth(row.url, **kwargs)
        await auth._initialize()
        refresh = await auth._refresh_token()
        assert str(refresh.url) == "https://oauth2.googleapis.com/token"
        assert parse_qs(refresh.content.decode())["refresh_token"] == ["r"]

    asyncio.run(exercise())


def test_google_personal_account_error_is_actionable_and_provider_specific(studio):
    async def exercise(url):
        flow = mcp_connectors.SignInFlow("s", CALLBACK, "Example", authorization_url = url)
        flow.callback = asyncio.get_running_loop().create_future()
        mcp_connectors.complete_callback(flow, {"error": "client_user_mismatch"})
        with pytest.raises(mcp_connectors.SignInError) as error:
            await flow.wait_for_callback()
        return str(error.value)

    google = asyncio.run(exercise("https://accounts.google.com/o/oauth2/v2/auth"))
    assert "Personal mode" in google and "account that created" in google
    other = asyncio.run(exercise("https://accounts.google.com.example.org/authorize"))
    assert "client_user_mismatch" in other and "Google" not in other


def test_google_credentials_follow_only_matching_catalog_rows(studio, monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_ID", "operator")
    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_SECRET", "private")
    other = "https://example.com/mcp"
    assert not mcp_connectors.connector_oauth_kwargs(
        {"connector_id": "gmail", "url": other, "use_oauth": True}
    )
    row = _google_row()
    with pytest.raises(HTTPException, match = "mismatch"):
        _create(other, connector_id = "gmail", oauth_client_id = "client")
    with pytest.raises(HTTPException, match = "mismatch"):
        asyncio.run(
            routes.create_mcp_server(
                McpServerCreate(display_name = "Gmail", connector_id = "gmail", url = row.url),
                current_subject = "u",
            )
        )
    changed = asyncio.run(
        routes.update_mcp_server(row.id, McpServerUpdate(url = other), current_subject = "u")
    )
    assert changed.connector_id is None and not changed.has_oauth_client_secret
    assert "oauth_client_id" not in mcp_client.oauth_client_kwargs(
        mcp_servers_db.get_server(row.id)
    )


def test_google_app_change_updates_every_saved_app_and_retires_sessions(studio):
    from models.mcp_servers import McpGoogleClientUpdate
    from fastapi import HTTPException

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


def test_web_logins_at_same_url_are_independent(studio, oauth_server):
    a, b = [_create(f"{oauth_server}/mcp") for _ in range(2)]
    asyncio.run(_sign_in(a, oauth_server))
    states = lambda: {
        s.server_id: s.state for s in asyncio.run(routes.list_auth_state(current_subject = "u"))
    }
    assert states() == {a: "signed_in", b: "signed_out"}
    asyncio.run(_sign_in(b, oauth_server))
    asyncio.run(routes.sign_out_mcp_server(a, current_subject = "u"))
    assert states() == {a: "signed_out", b: "signed_in"}


def test_disabling_oauth_while_waiting_cancels_the_grant(studio, oauth_server):
    server = _create(f"{oauth_server}/mcp")

    async def run():
        result = await routes.start_oauth_sign_in(
            server, McpOAuthStart(callback_url = CALLBACK), current_subject = "u"
        )
        flow = mcp_connectors.get_flow(result["flow_id"])
        await routes.update_mcp_server(
            server, McpServerUpdate(use_oauth = False), current_subject = "u"
        )
        assert flow.status == "cancelled"
        with pytest.raises(mcp_connectors.SignInError):
            mcp_connectors.complete_callback(flow, {"code": "late"})
        assert mcp_client.get_cached_tools(server) is None
        assert not mcp_servers_db.get_server(server)["oauth_flow"]

    asyncio.run(run())


def test_manage_server_test_uses_saved_connector_without_opening_a_browser(studio, monkeypatch):
    from models.mcp_servers import McpServerTestRequest

    row = _google_row()
    seen = {}

    async def list_tools(**kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(routes, "list_tools_async", list_tools)
    asyncio.run(
        routes.test_mcp_server(
            McpServerTestRequest(
                url = row.url, server_id = row.id, use_oauth = True, oauth_client_id = "client"
            ),
            current_subject = "u",
        )
    )
    assert seen["oauth_flow"] == "web" and seen["timeout"] < 30
    assert seen["oauth_client_secret"] == "secret" and seen["oauth_scopes"]


def test_cancel_only_discards_unchanged_provisional_rows(studio):
    from fastapi import HTTPException

    server = _create("https://example.test/mcp")
    original = mcp_servers_db.get_server(server)["updated_at"]
    mcp_servers_db.update_server(server, {"display_name": "Keep"})
    with pytest.raises(HTTPException) as exc:
        asyncio.run(routes.delete_mcp_server(server, current_subject = "u", if_updated_at = original))
    assert exc.value.status_code == 412
    row = mcp_servers_db.get_server(server)
    assert row["display_name"] == "Keep"
    asyncio.run(
        routes.delete_mcp_server(server, current_subject = "u", if_updated_at = row["updated_at"])
    )
    assert mcp_servers_db.get_server(server) is None


@pytest.mark.parametrize(
    ("app", "allowed", "blocked"),
    [
        ("gmail", "create_draft", "send_message"),
        ("google-calendar", "list_events", "delete_event"),
        ("google-drive", "search_files", "share_file"),
    ],
)
def test_google_anonymous_tool_catalog_respects_granted_scope(
    studio, monkeypatch, app, allowed, blocked
):
    from contextlib import asynccontextmanager
    from mcp.types import Tool
    from core.inference import tools

    row = _google_row(app)
    mcp_servers_db.update_server(row.id, {"is_enabled": True})
    server = mcp_servers_db.get_server(row.id)

    class Client:
        async def list_tools(self):
            return [Tool(name = name, inputSchema = {"type": "object"}) for name in (allowed, blocked)]

    @asynccontextmanager
    async def client(*args, **kwargs):
        yield Client()

    monkeypatch.setattr(mcp_client, "_client", client)
    kwargs = _google_tokens(row, None)
    listed = asyncio.run(mcp_client.list_tools_async(row.url, use_oauth = True, **kwargs))
    assert [t["name"] for t in listed] == [allowed]
    assert mcp_client.tool_enabled(server, allowed)
    assert not mcp_client.tool_enabled(server, blocked)
    assert "turned off" in tools.execute_tool(f"mcp__{row.id}__{blocked}", {})
    assert not routes._row_still_matches(row.id, server, blocked)
    assert not mcp_client.tool_enabled(
        {**server, "disabled_tools_json": json.dumps([allowed])}, allowed
    )


@pytest.mark.parametrize("status", [403, 429])
def test_scope_denial_or_rate_limit_keeps_the_saved_web_login(studio, status):
    from mcp.client.auth import oauth2
    from mcp.shared.auth import OAuthToken

    http = getattr(oauth2, "httpx2", None) or oauth2.httpx
    row = _google_row()
    kwargs = mcp_client.oauth_client_kwargs(mcp_servers_db.get_server(row.id))

    async def exercise():
        auth = mcp_client._oauth(row.url, **kwargs)
        await auth.token_storage_adapter.set_tokens(
            OAuthToken(access_token = "read-only", token_type = "Bearer", expires_in = 3600)
        )
        request = http.Request("POST", row.url)
        flow = auth.async_auth_flow(request)
        assert await anext(flow) is request
        catalog = mcp_client.McpToolList([{"name": "read"}])
        catalog.oauth_session = kwargs["oauth_session"]
        mcp_client.cache_tools(row.id, catalog)
        headers = {"WWW-Authenticate": 'Bearer error="insufficient_scope"'} if status == 403 else {}
        denied = http.Response(status, request = request, headers = headers)
        with pytest.raises(StopAsyncIteration):
            await flow.asend(denied)
        assert await mcp_client.oauth_sign_in_state(row.url, **kwargs) == "signed_in"
        assert mcp_client.get_cached_tools(row.id) is catalog

    asyncio.run(exercise())


def test_connector_chat_access_is_on_by_default_and_respects_selection(studio):
    from core.inference import tools

    connector = _google_row()
    legacy = asyncio.run(
        routes.create_mcp_server(
            McpServerCreate(display_name = "Existing", url = "https://example.test/mcp"),
            current_subject = "u",
        )
    )
    assert legacy.is_enabled

    def enabled(selection):
        token = tools._MCP_SERVER_IDS.set(selection)
        try:
            return {r["id"] for r in tools._enabled_mcp_servers(mcp_servers_db.list_servers())}
        finally:
            tools._MCP_SERVER_IDS.reset(token)

    assert enabled(None) == {legacy.id, connector.id}
    asyncio.run(
        routes.update_mcp_server(
            connector.id, McpServerUpdate(is_enabled = False), current_subject = "u"
        )
    )
    assert enabled(None) == {legacy.id}
    assert not enabled(frozenset({connector.id}))
    asyncio.run(
        routes.update_mcp_server(
            connector.id, McpServerUpdate(is_enabled = True), current_subject = "u"
        )
    )
    assert enabled(None) == {legacy.id, connector.id}
    assert enabled(frozenset({legacy.id})) == {legacy.id}
    assert not enabled(frozenset())


def test_failed_account_switch_preserves_existing_session(studio, oauth_server):
    server = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server, oauth_server))
    before = mcp_servers_db.get_server(server)["oauth_session"]
    failed = asyncio.run(_sign_in(server, oauth_server, allow = False))
    assert failed.status == "failed"
    assert mcp_servers_db.get_server(server)["oauth_session"] == before
    assert asyncio.run(routes.refresh_mcp_server_tools(server, current_subject = "u")).ok


def _google_tokens(row, scope):
    from mcp.shared.auth import OAuthToken

    kwargs = mcp_client.oauth_client_kwargs(mcp_servers_db.get_server(row.id))
    adapter = mcp_client._oauth(row.url, **kwargs).token_storage_adapter
    asyncio.run(
        adapter.set_tokens(OAuthToken(access_token = "test", token_type = "Bearer", scope = scope))
    )
    return kwargs


@pytest.mark.parametrize("grant", ["read", "draft", "both", "unrelated"])
def test_gmail_granular_consent_survives_refresh_and_blocks_cached_calls(
    studio, monkeypatch, grant
):
    from contextlib import asynccontextmanager

    from mcp.types import Tool

    row = _google_row()
    gmail = mcp_connectors.get_connector("gmail")
    read, draft = gmail.scopes
    scopes = {"read": read, "draft": draft, "both": read + " " + draft, "unrelated": "openid"}
    kwargs = _google_tokens(row, scopes[grant])

    async def refresh():
        from mcp.client.auth import oauth2

        http = getattr(oauth2, "httpx2", None) or oauth2.httpx
        auth = mcp_client._oauth(row.url, **kwargs)
        await auth._initialize()
        # Exercise the SDK's real refresh handling with no scope in the reply.
        response = http.Response(200, json = {"access_token": "new", "token_type": "Bearer"})
        assert await auth._handle_refresh_response(response)

    asyncio.run(refresh())
    available = set()
    if grant in ("draft", "both"):
        available.update(["create_draft", "get_draft", "update_draft", "list_drafts"])
    if grant in ("read", "both"):
        available.update(gmail.allowed_tools - {"create_draft", "update_draft"})
    attempted = []

    class Client:
        async def list_tools(self):
            return [
                Tool(name = n, inputSchema = {"type": "object"})
                for n in gmail.allowed_tools | {"send_message"}
            ]

        async def call_tool(self, name, args, **kw):
            attempted.append(name)
            raise AssertionError("This call was outside the grant")

    @asynccontextmanager
    async def client(*args, **kw):
        yield Client()

    monkeypatch.setattr(mcp_client, "_client", client)
    listed = asyncio.run(mcp_client.list_tools_async(row.url, use_oauth = True, **kwargs))
    assert {t["name"] for t in listed} == available
    denied = {"send_message", "search_threads", "create_draft"} - available
    for name in denied:
        result = mcp_client.call_tool_sync(row.url, None, name, {}, use_oauth = True, **kwargs)
        assert "outside the permissions" in result
        with pytest.raises(PermissionError, match = "outside the permissions"):
            mcp_client.call_tool_structured_sync(
                row.url, None, name, {}, timeout = 5, use_oauth = True, **kwargs
            )
    assert not attempted


def _google_form():
    from mcp.types import ElicitRequestFormParams
    return ElicitRequestFormParams(
        message = "Synthetic preview",
        mode = "form",
        requested_schema = {
            "type": "object",
            "required": ["approval_choice"],
            "properties": {
                "approval_choice": {
                    "type": "string",
                    "title": "Confirm the action?",
                    "enum": [
                        "ALLOW_ONCE",
                        "ALLOW_AUDIENCE_ALWAYS",
                        "ALLOW_TOOL_ALWAYS",
                        "DENY_ONCE",
                    ],
                }
            },
        },
    )


@pytest.mark.parametrize("decision", ["allow", "deny", "dismiss"])
def test_google_approval_is_private_explicit_and_one_shot(studio, monkeypatch, decision):
    from fastapi import HTTPException
    from fastmcp import Client, Context, FastMCP
    from mcp import types

    from core.inference import tool_stream_exec, tools
    from models.mcp_servers import McpGoogleApproval
    from state import tool_approvals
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
        assert (
            run_as(
                AccountContext("other", "other"),
                tool_approvals.google_approval_preview,
                key,
                "chat",
            )
            is None
        )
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
        lambda output: tools.execute_tool(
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


def test_google_approval_declines_unsupported_forms_edits_and_cancellation(studio):
    import threading

    from state import tool_approvals

    async def exercise():
        gmail = mcp_connectors.get_connector("gmail")
        events = []
        cancel = threading.Event()
        handler = mcp_connectors.google_approval_handler(
            gmail, "create_draft", "", events.append, cancel, None
        )
        form = _google_form()
        form.requested_schema["properties"]["password"] = {"type": "string"}
        assert (await handler("test", None, form, None)).action == "decline"
        assert events == []
        task = asyncio.create_task(handler("test", None, _google_form(), None))
        await asyncio.sleep(0)
        key = events[0]["google_approval"]
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not tool_approvals.tool_decision_is_pending(key)

        def edited(event):
            cancel.set()
            assert tool_approvals.resolve_tool_decision(
                event["google_approval"], "allow", session_id = "", google_approval = True
            )

        handler = mcp_connectors.google_approval_handler(
            gmail, "create_draft", "", edited, None, lambda: not cancel.is_set()
        )
        assert (await handler("test", None, _google_form(), None)).action == "decline"

    asyncio.run(exercise())


def _states():
    return {s.server_id: s.state for s in asyncio.run(routes.list_auth_state(current_subject = "u"))}


def test_a_401_on_an_unexpired_token_refreshes_instead_of_signing_out(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    server_id = _create(url)
    asyncio.run(_sign_in(server_id, oauth_server))
    kwargs = mcp_client.oauth_client_kwargs(mcp_servers_db.get_server(server_id))
    adapter = mcp_client._oauth(url, **kwargs).token_storage_adapter

    async def server_dropped_the_access_token():
        tokens = await adapter.get_tokens()
        stale = tokens.model_copy(update = {"access_token": "rotated-away"})
        await adapter._storage_oauth_token.put(
            key = adapter._get_token_cache_key(), value = stale, ttl = 3600
        )

    asyncio.run(server_dropped_the_access_token())
    out = mcp_client.call_tool_sync(url, None, "whoami", {}, timeout = 60, use_oauth = True, **kwargs)
    assert "signed in as test-user" in out
    tokens = asyncio.run(adapter.get_tokens())
    assert tokens.access_token != "rotated-away" and tokens.refresh_token
    assert _states() == {server_id: "signed_in"}


def test_use_in_chat_and_rename_do_not_cancel_a_pending_sign_in(studio, oauth_server):
    server = _create(f"{oauth_server}/mcp")
    mcp_servers_db.update_server(server, {"is_enabled": 0})

    async def run():
        result = await routes.start_oauth_sign_in(
            server, McpOAuthStart(callback_url = CALLBACK), current_subject = "u"
        )
        flow = mcp_connectors.get_flow(result["flow_id"])
        await routes.update_mcp_server(
            server, McpServerUpdate(is_enabled = True, display_name = "Renamed"), current_subject = "u"
        )
        assert flow.status == "waiting"
        params = await asyncio.to_thread(_approve, result["authorization_url"], oauth_server, True)
        mcp_connectors.complete_callback(flow, params)
        await asyncio.wait_for(flow.task, 30)
        assert flow.status == "connected", flow.error

    asyncio.run(run())
    assert _states() == {server: "signed_in"}


def test_use_in_chat_toggle_keeps_the_tool_list_but_hides_it_from_the_model(studio, oauth_server):
    from core.inference import tools as tools_module

    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    for enabled in (False, True):
        asyncio.run(
            routes.update_mcp_server(
                server_id, McpServerUpdate(is_enabled = enabled), current_subject = "u"
            )
        )
        listed = routes.list_mcp_server_tools(server_id, current_subject = "u")
        assert [tool["name"] for tool in listed] == ["whoami", "list_issues", "delete_project"]
        specs, _ = tools_module.cached_mcp_tools()
        offered = asyncio.run(tools_module.get_enabled_mcp_tools())
        for catalog in (specs, offered):
            assert any(f"mcp__{server_id}__" in s["function"]["name"] for s in catalog) is enabled
        if not enabled:
            refused = tools_module.execute_tool(f"mcp__{server_id}__whoami", {}, timeout = 10)
            assert "is disabled" in refused


def _legacy_row(url: str) -> str:
    from mcp.shared.auth import OAuthToken

    row = asyncio.run(
        routes.create_mcp_server(
            McpServerCreate(display_name = "Legacy", url = url, use_oauth = True, is_enabled = True),
            current_subject = "u",
        )
    )
    assert not mcp_servers_db.get_server(row.id)["oauth_flow"]
    token = OAuthToken(access_token = "legacy-at", token_type = "Bearer", refresh_token = "legacy-rt")
    asyncio.run(mcp_client._oauth(url).token_storage_adapter.set_tokens(token))
    return row.id


def _url_token(url: str):
    return asyncio.run(mcp_client._oauth(url).token_storage_adapter.get_tokens())


def test_a_legacy_row_signed_in_on_the_web_drops_its_url_token(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    server_id = _legacy_row(url)
    assert asyncio.run(_sign_in(server_id, oauth_server)).status == "connected"
    assert mcp_servers_db.get_server(server_id)["oauth_flow"] == "web"
    assert _url_token(url) is None
    assert _states() == {server_id: "signed_in"}


def test_a_url_token_another_legacy_row_uses_is_kept(studio, oauth_server):
    url = f"{oauth_server}/mcp"
    converted, other = _legacy_row(url), _legacy_row(url)
    assert asyncio.run(_sign_in(converted, oauth_server)).status == "connected"
    assert _url_token(url).access_token == "legacy-at"
    assert _states() == {converted: "signed_in", other: "signed_in"}


def _authorizing_flow(answer):
    from types import SimpleNamespace

    seen = []

    def handler(request):
        seen.append(str(request.url))
        return answer(request)

    auth = SimpleNamespace(
        httpx_client_factory = lambda: httpx.AsyncClient(transport = httpx.MockTransport(handler)),
        _static_client_info = None,
    )
    return auth, seen


@pytest.mark.parametrize("fresh", [False, True])
def test_switch_account_asks_the_provider_for_its_account_picker(studio, oauth_server, fresh):
    server_id = _create(f"{oauth_server}/mcp")
    asyncio.run(_sign_in(server_id, oauth_server))
    before = mcp_servers_db.get_server(server_id)["oauth_session"]

    async def switch():
        flow = await routes.start_oauth_sign_in(
            server_id, McpOAuthStart(callback_url = CALLBACK, fresh = fresh), current_subject = "u"
        )
        prompt = parse_qs(urlsplit(flow["authorization_url"]).query).get("prompt")
        params = await asyncio.to_thread(_approve, flow["authorization_url"], oauth_server, True)
        live = mcp_connectors.get_flow(flow["flow_id"])
        mcp_connectors.complete_callback(live, params)
        await asyncio.wait_for(live.task, 30)
        return prompt, live.status

    prompt, status = asyncio.run(switch())
    assert prompt == (["select_account"] if fresh else None)
    assert status == "connected"
    assert mcp_servers_db.get_server(server_id)["oauth_session"] != before
    assert _states() == {server_id: "signed_in"}


def test_switch_account_keeps_the_provider_prompt_and_drops_a_refused_picker():
    base = "https://as.test/authorize?client_id=c&state=s1&redirect_uri=" + CALLBACK

    def refuses_picker(request):
        if "select_account" in request.url.params.get("prompt", ""):
            return httpx.Response(
                302, headers = {"location": f"{CALLBACK}?error=invalid_request&state=s1"}
            )
        return httpx.Response(302, headers = {"location": "https://as.test/login"})

    auth, seen = _authorizing_flow(refuses_picker)
    flow = mcp_connectors.SignInFlow("s", CALLBACK, "Example", fresh = True)
    asyncio.run(flow.authorize(auth, base))
    assert flow.status == "waiting" and flow.authorization_url == base and len(seen) == 2

    auth, seen = _authorizing_flow(lambda request: httpx.Response(400, text = "unknown prompt"))
    flow = mcp_connectors.SignInFlow("s", CALLBACK, "Example", fresh = True)
    with pytest.raises(Exception, match = "OAuth client not found"):
        asyncio.run(flow.authorize(auth, base))
    assert len(seen) == 2

    auth, seen = _authorizing_flow(lambda request: httpx.Response(200))
    flow = mcp_connectors.SignInFlow("s", CALLBACK, "Example", fresh = True)
    asyncio.run(flow.authorize(auth, base + "&prompt=consent"))
    assert parse_qs(urlsplit(flow.authorization_url).query)["prompt"] == ["consent select_account"]
    assert len(seen) == 1


def test_switch_then_delete_retires_the_only_legacy_grant(studio, oauth_server):
    """The final user of the old URL-keyed grant has migrated to a web session."""
    from core.inference import tools

    url = f"{oauth_server}/mcp"
    config = McpServerCreate(display_name = "Legacy", url = url, use_oauth = True)

    async def run():
        row = await routes.create_mcp_server(config, current_subject = "u")
        assert row.oauth_flow is None

        # Use the local consent page instead of launching a system browser.
        # Omitting oauth_session writes to the pre-connectors URL-keyed store.
        flow = mcp_connectors.SignInFlow(row.id, CALLBACK, row.display_name)
        listing = asyncio.create_task(
            mcp_client.list_tools_async(url = url, use_oauth = True, oauth_web = flow, timeout = 30)
        )
        await asyncio.wait_for(flow.url_ready.wait(), timeout = 15)
        answer = await asyncio.to_thread(_approve, flow.authorization_url, oauth_server)
        mcp_connectors.complete_callback(flow, answer)
        await listing

        async def identity():
            return await asyncio.to_thread(
                tools.execute_tool, f"mcp__{row.id}__whoami", {}, timeout = 15
            )

        original = await identity()
        assert "test-user" in original
        declined = await _sign_in(row.id, oauth_server, allow = False)
        assert declined.status == "failed"
        assert await identity() == original
        switched = await _sign_in(row.id, oauth_server)
        assert switched.status == "connected"
        current = await identity()
        assert "test-user" in current and current != original
        await routes.sign_out_mcp_server(row.id, current_subject = "u")
        await routes.delete_mcp_server(row.id, current_subject = "u")
        recreated = await routes.create_mcp_server(config, current_subject = "u")
        states = await routes.list_auth_state(current_subject = "u")
        assert {s.server_id: s.state for s in states} == {recreated.id: "signed_out"}

    asyncio.run(run())


@pytest.mark.parametrize("web", [False, True])
@pytest.mark.parametrize("public", [False, True])
def test_refresh_preserves_negotiated_registration(studio, web, public):
    """Restore both public clients and providers that require the issued secret."""
    from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

    url = "https://example.test/mcp"
    options = dict(oauth_flow = "web", oauth_session = "demo") if web else {}

    async def run():
        auth = mcp_client._oauth(url, **options)
        auth.context.oauth_metadata = OAuthMetadata(
            issuer = "https://example.test",
            authorization_endpoint = "https://example.test/authorize",
            token_endpoint = "https://example.test/token",
            token_endpoint_auth_methods_supported = (
                ["none", "client_secret_post"] if public else ["client_secret_basic"]
            ),
        )
        info = OAuthClientInformationFull(
            client_id = "test-client",
            client_secret = "fixture-secret",
            redirect_uris = [CALLBACK],
            token_endpoint_auth_method = "none",
        )
        await auth.token_storage_adapter.set_client_info(info)
        await auth.token_storage_adapter.set_tokens(
            OAuthToken(access_token = "test-access", refresh_token = "test-refresh", expires_in = 1)
        )
        expected = "none" if public else "client_secret_basic"
        assert info.token_endpoint_auth_method == expected
        # Construct the refresh request without sending it.
        restored = mcp_client._oauth(url, **options)
        await restored._initialize()
        request = await restored._refresh_token()
        assert ("Authorization" in request.headers) == (not public)
        assert restored.context.client_info.token_endpoint_auth_method == expected

    asyncio.run(run())


@pytest.mark.parametrize("trigger", ["check_connection", "chat_call"])
def test_known_revocation_removes_tools_from_chat(studio, oauth_server, trigger):
    from core.inference import tools

    server_id = _create(f"{oauth_server}/mcp")
    flow = asyncio.run(_sign_in(server_id, oauth_server))
    assert flow.status == "connected"
    prefix = f"mcp__{server_id}__"

    def advertised():
        return [
            spec["function"]["name"]
            for spec in asyncio.run(tools.get_enabled_mcp_tools())
            if spec["function"]["name"].startswith(prefix)
        ]

    assert prefix + "whoami" in advertised()
    httpx.post(f"{oauth_server}/admin/revoke", timeout = 10).raise_for_status()
    if trigger == "check_connection":
        result = asyncio.run(routes.refresh_mcp_server_tools(server_id, current_subject = "u"))
        assert not result.ok and result.sign_in_required and "Sign in" in result.error
    else:
        result = tools.execute_tool(prefix + "whoami", {}, timeout = 15)
        assert "Sign in" in result
    states = asyncio.run(routes.list_auth_state(current_subject = "u"))
    assert {s.server_id: s.state for s in states} == {server_id: "signed_out"}
    assert advertised() == []


def test_migration_preserves_a_shared_legacy_grant_until_last_row_leaves(studio, oauth_server):
    from mcp.shared.auth import OAuthToken
    async def run():
        url = f"{oauth_server}/mcp"
        first, second = [
            await routes.create_mcp_server(
                McpServerCreate(display_name = name, url = address, use_oauth = True),
                current_subject = "u",
            )
            for name, address in (("First", url), ("Second", url + "/"))
        ]
        await mcp_client._oauth(url).token_storage_adapter.set_tokens(
            OAuthToken(access_token = "shared", expires_in = 3600)
        )
        assert (await _sign_in(first.id, oauth_server)).status == "connected"
        assert await mcp_client.oauth_sign_in_state(second.url) == "signed_in"
        await routes.delete_mcp_server(second.id, current_subject = "u")
        assert await mcp_client.oauth_sign_in_state(url) == "signed_out"
        assert (await routes.list_auth_state(current_subject = "u"))[0].state == "signed_in"

    asyncio.run(run())


def test_late_revocation_cannot_remove_a_new_session_catalog(studio):
    tools = mcp_client.McpToolList([{"name": "new"}])
    tools.oauth_session = "new"
    mcp_client.cache_tools("server", tools)
    mcp_client._invalidate_oauth_catalog("server", "previous")
    assert mcp_client.get_cached_tools("server") is tools
    mcp_client._invalidate_oauth_catalog("server", "new")
    assert mcp_client.get_cached_tools("server") is None


def test_permission_inventory_includes_app_tools_and_resource_reader(studio):
    from core.inference import tools

    server_id = _create("https://example.test/mcp")
    listed = mcp_client.McpToolList(
        [
            {"name": "public"},
            {"name": "app", "meta": {"ui": {"visibility": ["app"]}}},
        ]
    )
    listed.resources = [{"uri": "file:///example"}]
    mcp_client.cache_tools(server_id, listed)

    def names(permissions = False):
        return [
            tool["name"]
            for tool in routes.list_mcp_server_tools(
                server_id, current_subject = "u", permissions = permissions
            )
        ]

    assert names() == ["public"]
    inventory = names(True)
    assert inventory == ["public", "app", "read_resource"]
    asyncio.run(
        routes.update_mcp_server(
            server_id, McpServerUpdate(disabled_tools = inventory), current_subject = "u"
        )
    )
    assert names(True) == inventory
    row = mcp_servers_db.get_server(server_id)
    assert not mcp_client.tool_enabled(row, "app")
    assert not tools._mcp_specs_for_server(row, tools._catalog_tools(row))
    listed.append({"name": "read_resource"})
    assert names(True) == inventory


def test_resource_discovery_must_not_republish_a_revoked_catalog(studio):
    class Client:
        async def list_resources_mcp(self, cursor):
            raise mcp_client.McpSignInRequired()

    with pytest.raises(mcp_client.McpSignInRequired):
        asyncio.run(mcp_client._list_resources(Client(), mcp_client.McpToolList()))


def test_missing_google_grant_invalidates_only_the_saved_session(studio):
    row = _google_row()
    kwargs = mcp_client.oauth_client_kwargs(mcp_servers_db.get_server(row.id))
    catalog = mcp_client.McpToolList([{"name": "read"}])
    catalog.oauth_session = kwargs["oauth_session"]
    mcp_client.cache_tools(row.id, catalog)
    with pytest.raises(mcp_client.McpSignInRequired):
        asyncio.run(mcp_client._granted_tools(row.url, {**kwargs, "oauth_isolated": True}))
    assert mcp_client.get_cached_tools(row.id) is catalog
    with pytest.raises(mcp_client.McpSignInRequired):
        asyncio.run(mcp_client._granted_tools(row.url, kwargs))
    assert mcp_client.get_cached_tools(row.id) is None
