# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import os
import socket
import subprocess
import sys
import textwrap
import time

import pytest

pytest.importorskip("fastmcp")
pytest.importorskip("uvicorn")

import routes.mcp_servers as routes_mcp
from core.inference import mcp_client, mcp_connectors
from core.inference import tools
from models.mcp_servers import (
    McpServerCreate,
    McpServerImportRequest,
    McpServerTestRequest,
    McpServerUpdate,
)
from storage import mcp_servers_db as db

GOOD = {"Authorization": "Bearer good-token"}
WRONG = {"Authorization": "Bearer wrong-token"}

_SERVER = """
import asyncio, json, socket, sys
import uvicorn
from fastmcp import FastMCP

mcp = FastMCP("vault")


@mcp.tool
def get_secret_code(name: str) -> str:
    return f"VAULT-{name.upper()}"


inner = mcp.http_app()
sse = mcp.http_app(path="/sse", transport="sse")


async def app(scope, receive, send):
    if scope["type"] != "http":
        return await inner(scope, receive, send)
    valid, status, *login = open(sys.argv[1]).read().split()
    if login == ["published"] and scope["path"] == "/.well-known/oauth-authorization-server":
        ok = {"type": "http.response.start", "status": 200, "headers": []}
        await send(ok)
        found = json.dumps({"authorization_endpoint": "http://127.0.0.1/authorize"}).encode()
        return await send({"type": "http.response.body", "body": found})
    if login == ["published"] and scope["path"] == "/.well-known/oauth-protected-resource":
        await asyncio.sleep(30)
    if dict(scope["headers"]).get(b"authorization", b"").decode() == f"Bearer {valid}":
        return await (inner if scope["path"].startswith("/mcp") else sse)(scope, receive, send)
    body = json.dumps({"error": "invalid_token"}).encode()
    challenge = b'Bearer resource_metadata="http://127.0.0.1/"' if login == ["advertised"] else b"Bearer"
    headers = [(b"content-type", b"application/json"), (b"www-authenticate", challenge)]
    await send({"type": "http.response.start", "status": int(status), "headers": headers})
    await send({"type": "http.response.body", "body": body})


sock = socket.socket()
sock.bind(("127.0.0.1", 0))
print(f"PORT {sock.getsockname()[1]}", flush=True)
uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
"""


class Vault:
    def __init__(self, url, policy):
        self.url, self._policy = url, policy

    def accept(
        self,
        token,
        otherwise = 401,
        login = "",
    ):
        self._policy.write_text(f"{token} {otherwise} {login}")


@pytest.fixture(scope = "module")
def vault(tmp_path_factory):
    root = tmp_path_factory.mktemp("vault")
    script, policy = root / "vault_server.py", root / "policy.txt"
    script.write_text(textwrap.dedent(_SERVER))
    policy.write_text("good-token 401")
    proc = subprocess.Popen(
        [sys.executable, str(script), str(policy)],
        env = dict(os.environ, PYTHONUNBUFFERED = "1"),
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
    )
    first = proc.stdout.readline()
    if not first.startswith("PORT "):
        proc.wait(15)
        raise RuntimeError(f"server died:\n{first}{proc.stdout.read()}")
    port = int(first.split()[1])
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout = 0.5):
                break
        except OSError:
            time.sleep(0.2)
    try:
        yield Vault(f"http://127.0.0.1:{port}/mcp/", policy)
    finally:
        mcp_client.close_mcp_sessions()
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(autouse = True)
def fresh(vault):
    vault.accept("good-token")
    yield
    mcp_client.close_mcp_sessions()


def _test_connection(url, headers):
    request = McpServerTestRequest(url = url, headers = headers)
    return asyncio.run(routes_mcp.test_mcp_server(request, current_subject = "u"))


def _listed(server_id):
    rows = routes_mcp.list_mcp_servers(current_subject = "u")
    return next(row for row in rows if row.id == server_id)


@pytest.mark.parametrize("headers", [None, WRONG])
@pytest.mark.parametrize(
    "status, reason", [(401, "refused the token (HTTP 401"), (403, "refused access (HTTP 403")]
)
def test_test_connection_says_the_server_refused_the_token(vault, status, reason, headers):
    vault.accept("good-token", otherwise = status)
    result = _test_connection(vault.url, headers)
    assert result.ok is False
    if headers is None and status == 401:
        assert result.needs_token is True and "access token" in result.error
        return
    assert result.error.startswith(f"The server {reason}")
    assert "Authorization header" in result.error
    assert "wrong-token" not in result.error and "invalid_token" not in result.error


def test_test_connection_passes_with_the_right_token(vault):
    result = _test_connection(vault.url, GOOD)
    assert result.ok is True and result.tool_count == 1


@pytest.mark.parametrize("path", ["/mcp/", "/sse"])
@pytest.mark.parametrize("scope", [None, "s=chat:t=thread"])
@pytest.mark.parametrize("status", [401, 403])
def test_a_tool_call_says_the_server_refused_the_token(vault, scope, status, path):
    args = (vault.url.replace("/mcp/", path), GOOD, "get_secret_code", {"name": "alice"})
    assert mcp_client.call_tool_sync(*args, timeout = 30, scope = scope) == "VAULT-ALICE"
    vault.accept("rotated-token", otherwise = status)
    result = mcp_client.call_tool_sync(*args, timeout = 30, scope = scope)
    assert result.startswith("Error: MCP tool 'get_secret_code' did not run: ")
    assert "the MCP server refused " in result and f"(HTTP {status}: " in result
    assert "calling it again will not help" in result


def test_a_refused_tool_call_names_the_server(vault):
    db.create_server(
        "0123456789abcdef", "Vault", vault.url, headers_json = '{"Authorization": "Bearer old"}'
    )
    result = tools.execute_tool("mcp__0123456789abcdef__get_secret_code", {"name": "a"}, timeout = 30)
    assert "did not run: 'Vault' refused the token (HTTP 401" in result


def test_a_refused_discovery_is_kept_for_the_server_list_until_a_probe_answers(vault):
    db.create_server(
        "0123456789abcdef",
        "Vault",
        vault.url,
        headers_json = '{"Authorization": "Bearer good-token"}',
    )
    vault.accept("rotated-token")
    assert asyncio.run(tools.get_enabled_mcp_tools()) == []
    assert mcp_client.in_failure_cooloff("0123456789abcdef")
    assert _listed("0123456789abcdef").probe_error.startswith(
        "The server refused the token (HTTP 401"
    )

    vault.accept("rotated-token", otherwise = 500)
    mcp_client._probe_cooloff_until.clear()
    assert asyncio.run(tools.get_enabled_mcp_tools()) == []
    assert _listed("0123456789abcdef").probe_error.endswith("(HTTP 500). Try again in a minute.")

    vault.accept("good-token")
    mcp_client._probe_cooloff_until.clear()
    found = asyncio.run(tools.get_enabled_mcp_tools())
    assert [tool["function"]["name"] for tool in found] == [
        "mcp__0123456789abcdef__get_secret_code"
    ]
    assert _listed("0123456789abcdef").probe_error is None


def test_refresh_says_the_server_refused_and_an_edit_clears_it(vault):
    db.create_server(
        "0123456789abcdef", "Vault", vault.url, headers_json = '{"Authorization": "Bearer old"}'
    )
    result = asyncio.run(
        routes_mcp.refresh_mcp_server_tools("0123456789abcdef", current_subject = "u")
    )
    assert result.ok is False and result.error.startswith("The server refused the token (HTTP 401")
    assert _listed("0123456789abcdef").probe_error == result.error
    mcp_client.invalidate_tool_cache("0123456789abcdef")
    assert _listed("0123456789abcdef").probe_error is None


@pytest.mark.parametrize("api_key", [None, "wrong-token"])
@pytest.mark.parametrize("transport", ["streamable_http", "sse"])
def test_data_recipe_load_tools_says_the_server_refused_the_token(vault, transport, api_key):
    pytest.importorskip("data_designer")
    from data_designer.engine.mcp import io as recipe_mcp
    from models.data_recipe import McpToolsListRequest
    from routes.data_recipe.mcp import list_mcp_tools

    endpoint = vault.url if transport == "streamable_http" else vault.url.replace("/mcp/", "/sse")
    provider = {"name": "vault", "provider_type": transport, "endpoint": endpoint}
    if api_key:
        provider["api_key"] = api_key
    try:
        result = list_mcp_tools(McpToolsListRequest(mcp_providers = [provider], timeout_sec = 30))
        assert result.providers[0].error == (
            "The server refused the token (HTTP 401: it is missing, wrong or expired). "
            "Check this provider's API key."
        )
        provider["api_key"] = "good-token"
        result = list_mcp_tools(McpToolsListRequest(mcp_providers = [provider], timeout_sec = 30))
        assert result.providers[0].tools == ["get_secret_code"]
    finally:
        recipe_mcp.clear_session_pool()
        recipe_mcp.clear_tools_cache()


def test_other_http_errors_keep_their_message(vault):
    vault.accept("good-token", otherwise = 500)
    result = _test_connection(vault.url, WRONG)
    assert result.ok is False and "refused" not in result.error
    called = mcp_client.call_tool_sync(
        vault.url, WRONG, "get_secret_code", {"name": "a"}, timeout = 30
    )
    assert called.startswith("Error: MCP tool 'get_secret_code' failed: ")


def test_an_oauth_client_keeps_its_own_401_handling():
    plain = mcp_client._tool_http_client_factory()
    http = sys.modules[type(plain).__module__.split(".")[0]]
    signed_in = mcp_client._tool_http_client_factory(auth = http.Auth())
    assert plain.event_hooks["response"] and not signed_in.event_hooks["response"]


def test_a_stopped_session_call_waits_for_its_rpc_to_unwind():
    cleaned = []

    async def rpc():
        try:
            await asyncio.sleep(30)
        finally:
            await asyncio.sleep(0.2)
            cleaned.append(True)

    async def stop_mid_call():
        mcp_client.watch_refusals()
        slot = mcp_client._PostSlot(None)
        call = asyncio.create_task(mcp_client._enqueued(mcp_client._PostTracker(), slot, rpc()))
        await asyncio.sleep(0.1)
        call.cancel()
        await asyncio.wait({call})
        return list(cleaned)

    assert asyncio.run(stop_mid_call()) == [True]


def test_a_tool_result_that_quotes_the_refusal_is_left_alone(vault, monkeypatch):
    db.create_server(
        "0123456789abcdef",
        "Vault",
        vault.url,
        headers_json = '{"Authorization": "Bearer good-token"}',
    )
    text = f'REFUSED_SERVER = "{mcp_client.REFUSED_SERVER}"'
    monkeypatch.setattr(tools, "call_tool_sync", lambda **kwargs: text)
    result = tools.execute_tool("mcp__0123456789abcdef__get_secret_code", {"name": "a"}, timeout = 30)
    assert result == text


def test_rate_limited_probe_does_not_report_a_bad_token(vault):
    vault.accept("good-token", otherwise = 429)
    db.create_server(
        "0123456789abcdef", "Vault", vault.url, headers_json = '{"Authorization": "Bearer old"}'
    )

    async def probe():
        pending = mcp_client.watch_refusals()
        result = await routes_mcp.refresh_mcp_server_tools("0123456789abcdef", current_subject = "u")
        assert not result.ok and "HTTP 429" in result.error and "Try again" in result.error
        assert mcp_client._REFUSALS.get() is pending and not pending

    asyncio.run(probe())
    problem = _listed("0123456789abcdef").probe_error
    assert "HTTP 429" in problem and "token" not in problem
    assert mcp_client.probe_refusal("0123456789abcdef") is None
    vault.accept("good-token", otherwise = 401)
    assert "HTTP 401" in _test_connection(vault.url, WRONG).error


def _import(servers):
    request = McpServerImportRequest(config = {"mcpServers": servers})
    result = asyncio.run(routes_mcp.import_mcp_servers(request, current_subject = "u"))
    assert result.errors == []
    return {row.display_name: row for row in result.created}


@pytest.mark.parametrize("login", ["advertised", "published"])
def test_an_imported_server_that_asks_for_a_login_is_saved_for_sign_in(vault, login, monkeypatch):
    vault.accept("good-token", login = login)
    monkeypatch.setattr(routes_mcp, "probe_timeout", lambda *_: 3.0)
    rows = _import({"Vault": {"url": vault.url}, "VS Code": {"type": "http", "url": vault.url}})
    rows |= _import({"Team": {"url": vault.url, "headers": {"X-Author-Team": "north"}}})
    for row in rows.values():
        assert row.use_oauth is True and row.oauth_flow == "web"
    states = asyncio.run(routes_mcp.list_auth_state(current_subject = "u"))
    assert {state.server_id: state.state for state in states} == {
        row.id: "signed_out" for row in rows.values()
    }


def test_an_imported_server_without_oauth_is_not_sent_to_sign_in(vault):
    row = _import({"Vault": {"url": vault.url}})["Vault"]
    assert row.use_oauth is False and row.oauth_flow is None


def test_an_imported_server_with_a_token_keeps_token_auth(vault):
    vault.accept("good-token", login = "advertised")
    rows = _import({"Good": {"url": vault.url, "headers": GOOD}})
    rows |= _import({"Wrong": {"url": vault.url, "headers": WRONG}})
    for name in (" X-API-Key ", "CONTEXT7_API_KEY", "PRIVATE-TOKEN", "X-MCP-Capability-Token"):
        rows |= _import({name: {"url": vault.url, "headers": {name: "expired"}}})
    for query in ("api_key=expired", "tavilyApiKey=expired"):
        rows |= _import({query: {"url": f"{vault.url}?{query}"}})
    for row in rows.values():
        assert row.use_oauth is False and row.oauth_flow is None
    assert rows["Good"].headers == GOOD


def test_import_contacts_no_server_that_is_off_or_uses_this_computers_values(monkeypatch):
    contacted = []

    async def listed(url, **_):
        contacted.append(url)
        return []

    monkeypatch.setattr(routes_mcp, "list_tools_async", listed)
    monkeypatch.setattr(routes_mcp, "_may_read_this_computer", lambda *_: True)
    monkeypatch.setenv("MADE_UP_VALUE", "from-this-computer")
    base = "https://mcp.example.com"
    rows = _import(
        {
            "Header": {"url": f"{base}/a", "headers": {"X-Workspace": "${MADE_UP_VALUE}"}},
            "Address": {"url": f"{base}/${{env:MADE_UP_VALUE}}/mcp"},
            "Off": {"url": f"{base}/off", "disabled": True},
            "Plain": {"url": f"{base}/plain"},
        }
    )
    assert contacted == [f"{base}/plain"]
    assert rows["Header"].headers == {"X-Workspace": "from-this-computer"}
    assert {name: row.is_enabled for name, row in rows.items()} == {
        "Header": True,
        "Address": True,
        "Off": False,
        "Plain": True,
    }


@pytest.mark.parametrize("login", ["advertised", "published"])
def test_a_server_not_contacted_on_import_offers_sign_in_on_refresh(vault, login, monkeypatch):
    vault.accept("good-token", login = login)
    monkeypatch.setattr(routes_mcp, "probe_timeout", lambda *_: 3.0)
    row = _import({"Off": {"url": vault.url, "disabled": True}})["Off"]
    assert row.use_oauth is False
    result = asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert result.sign_in_required is True and result.access_refused is True
    assert (_listed(row.id).use_oauth, _listed(row.id).oauth_flow) == (True, "web")


def _edit(row, **fields):  # fmt: skip
    edit = McpServerUpdate(**fields)
    asyncio.run(routes_mcp.update_mcp_server(row.id, edit, current_subject = "u"))


@pytest.mark.parametrize("renamed", [False, True])
def test_a_server_not_contacted_on_import_keeps_what_its_sign_in_asks_for(
    vault, monkeypatch, renamed
):
    vault.accept("good-token", login = "advertised")
    monkeypatch.setattr(routes_mcp, "probe_timeout", lambda *_: 3.0)
    auth = {"scopes": ["read"], "oauth_resource": "https://api.example.com"}
    row = _import({"Off": {"url": vault.url, "disabled": True, "auth": auth}})["Off"]
    if renamed:
        # What All Settings sends.
        _edit(row, display_name = "Vault", headers = {}, use_oauth = False)
    asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
    oauth = mcp_client.oauth_client_kwargs(db.get_server(row.id))
    assert (oauth["oauth_scopes"], oauth["oauth_resource"]) == (["read"], auth["oauth_resource"])


@pytest.mark.parametrize("headers, login", [(None, ""), (WRONG, "advertised")])
def test_refresh_keeps_token_auth_where_import_does(vault, headers, login):
    vault.accept("good-token", login = login)
    config = {"url": vault.url, "disabled": True, **({"headers": headers} if headers else {})}
    row = _import({"Off": config})["Off"]
    result = asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert not result.ok and not result.sign_in_required
    assert _listed(row.id).use_oauth is False


@pytest.mark.parametrize(
    "edits",
    [
        [{"url": "http://127.0.0.1:9/mcp"}, {"url": None}],
        [{"headers": {"X-Workspace": "mine"}}],
        [{"use_oauth": True}, {"use_oauth": False}],
    ],
    ids = ["address", "headers", "oauth"],
)
def test_an_edited_server_is_not_turned_into_a_sign_in_app(vault, edits):
    vault.accept("good-token", login = "advertised")
    row = _import({"Off": {"url": vault.url, "disabled": True}})["Off"]
    for edit in edits:
        _edit(row, **{k: vault.url if v is None else v for k, v in edit.items()})
    result = asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert result.access_refused and not result.sign_in_required
    assert _listed(row.id).use_oauth is False


def test_a_server_added_by_hand_is_not_turned_into_a_sign_in_app(vault):
    vault.accept("good-token", login = "advertised")
    server = McpServerCreate(display_name = "Vault", url = vault.url)
    row = asyncio.run(routes_mcp.create_mcp_server(server, current_subject = "u"))
    result = asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert result.access_refused and not result.sign_in_required
    assert _listed(row.id).use_oauth is False


@pytest.mark.parametrize("worked_on", ["import", "refresh"])
def test_one_refusal_does_not_turn_a_working_server_into_a_sign_in_app(
    vault, monkeypatch, worked_on
):
    async def listed(**_):
        return mcp_client.McpToolList([{"name": "lookup"}])

    with monkeypatch.context() as working:
        working.setattr(routes_mcp, "list_tools_async", listed)
        row = _import({"Open": {"url": vault.url, "disabled": worked_on == "refresh"}})["Open"]
        if worked_on == "refresh":
            result = asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
            assert result.ok
    vault.accept("good-token", login = "advertised")
    result = asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert result.access_refused and not result.sign_in_required
    assert _listed(row.id).use_oauth is False


def test_a_server_that_works_while_its_sign_in_is_looked_up_is_not_switched(vault, monkeypatch):
    row = _import({"Open": {"url": vault.url, "disabled": True}})["Open"]

    async def works_meanwhile(*_):
        mcp_client.save_tools(db.get_server(row.id), mcp_client.McpToolList([{"name": "lookup"}]))
        return True

    monkeypatch.setattr(routes_mcp, "offers_sign_in", works_meanwhile)
    result = asyncio.run(routes_mcp.refresh_mcp_server_tools(row.id, current_subject = "u"))
    assert result.access_refused and not result.sign_in_required
    assert _listed(row.id).use_oauth is False


def test_an_imported_catalog_app_signs_in_as_that_app(monkeypatch):
    async def list_without_login(**_):
        return []

    monkeypatch.setattr(routes_mcp, "list_tools_async", list_without_login)
    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_ID", "studio-client")
    monkeypatch.setenv("UNSLOTH_GOOGLE_MCP_CLIENT_SECRET", "studio-secret")
    drive = mcp_connectors.get_connector("google-drive")
    row = _import({"Drive": {"url": drive.url}})["Drive"]
    assert (row.connector_id, row.oauth_flow) == (drive.id, "web")
    oauth = mcp_client.oauth_client_kwargs(db.get_server(row.id))
    assert (oauth["oauth_client_id"], oauth["oauth_scopes"]) == (
        "studio-client",
        list(drive.scopes),
    )


def test_an_imported_app_that_only_takes_a_token_is_not_sent_to_sign_in(monkeypatch):
    async def refuse(**_):
        error = mcp_client.McpAccessRefused(401)
        error.mcp_probe_answer = {"oauth": True}
        raise error

    monkeypatch.setattr(routes_mcp, "list_tools_async", refuse)
    github = mcp_connectors.get_connector("github").url
    rows = _import({"GitHub": {"url": github}, "No slash": {"url": github.rstrip("/")}})
    rows |= _import({"Other": {"url": "https://mcp.example.com/mcp"}})
    assert {name: row.use_oauth for name, row in rows.items()} == {
        "GitHub": False,
        "No slash": False,
        "Other": True,
    }


def test_an_imported_server_that_forbids_access_is_not_sent_to_sign_in(vault):
    vault.accept("good-token", otherwise = 403, login = "advertised")
    row = _import({"Vault": {"url": vault.url}})["Vault"]
    assert row.use_oauth is False and row.oauth_flow is None


def test_an_imported_url_that_is_a_command_is_never_run(vault, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_ALLOW_STDIO_MCP", "1")
    marker = tmp_path / "ran"
    command = mcp_client.join_stdio_command([sys.executable, "-c", f"open({str(marker)!r}, 'w')"])
    request = McpServerImportRequest(config = {"mcpServers": {"cmd": {"url": command}}})
    asyncio.run(routes_mcp.import_mcp_servers(request, current_subject = "u", via_api_key = True))
    assert not marker.exists()
