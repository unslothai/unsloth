# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import secrets
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient
from fastmcp import FastMCP
from fastmcp.utilities.types import Image
from starlette.responses import PlainTextResponse

from auth import storage
from auth.authentication import create_access_token
from core.inference import mcp_client
from state import tool_policy

from .mcp_harness import LOCAL, PNG, isolated_auth  # noqa: F401  (fixture)
from .test_mcp_gate import LISTING, _rpc, _settings_and_mcp, bearer, live_key  # noqa: F401  (fixture)

LOGIN = "app-login-6f1d"
APP_TOOLS = {"find_app_tools", "use_app_tool"}
pytestmark = pytest.mark.usefixtures("isolated_auth")
READS, CHANGES = {"readOnlyHint": True}, {"readOnlyHint": False, "destructiveHint": True}


@pytest.fixture(scope = "module")
def chat_app():
    mcp, sent = FastMCP("Team chat"), []

    @mcp.tool(annotations = READS)
    def read_channel(channel: str) -> str:
        """Read the latest messages in a channel."""
        return f"{channel}: build is green"

    @mcp.tool(annotations = READS)
    def get_avatar() -> Image:
        """Get the picture of the signed-in user."""
        return Image(data = PNG, format = "png")

    @mcp.tool(annotations = READS)
    def get_topic(channel: str) -> str:
        """Get a channel's topic."""
        raise ValueError(f"{channel} is archived")

    @mcp.tool(annotations = CHANGES)
    def send_message(channel: str, text: str) -> str:
        """Send a message to a channel."""
        sent.append((channel, text))
        return "sent"

    inner = mcp.http_app(path = "/mcp", stateless_http = True)

    async def app(scope, receive, send):
        login = dict(scope.get("headers") or []).get(b"authorization")
        if scope["type"] == "http" and login != f"Bearer {LOGIN}".encode():
            return await PlainTextResponse("no", status_code = 401)(scope, receive, send)
        await inner(scope, receive, send)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level = "warning"))
    thread = threading.Thread(target = server.run, kwargs = {"sockets": [sock]}, daemon = True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{sock.getsockname()[1]}/mcp", sent
    server.should_exit = True
    thread.join(10)


class Studio:
    def __init__(self, http, key):
        self.http, self.key, self.answers = http, bearer(key), []
        self.owner = bearer(create_access_token(subject = storage.DEFAULT_ADMIN_USERNAME))

    def listed(self, key = None):
        return {tool["name"] for tool in _rpc(self.http, LISTING, key or self.key)["tools"]}

    def tool(
        self,
        name,
        key = None,
        **arguments,
    ):
        call = {"method": "tools/call", "params": {"name": name, "arguments": arguments}}
        answer = _rpc(self.http, {**LISTING, **call}, key or self.key)
        self.answers.append(json.dumps(answer))
        return answer

    def use(
        self,
        tool,
        app = None,
        key = None,
        **arguments,
    ):
        app_id = app or self.app
        return self.tool("use_app_tool", key, app_id = app_id, tool = tool, arguments = arguments)

    def add(self, name, url, **fields):
        body = {"display_name": name, "url": url, **fields}
        made = self.http.post("/api/mcp/servers/", json = body, headers = self.owner)
        assert made.status_code == 201, made.text
        return made.json()["id"]

    def edit(
        self,
        app = None,
        headers = None,
        **fields,
    ):
        url = f"/api/mcp/servers/{app or self.app}"
        return self.http.put(url, json = fields, headers = headers or self.owner)


@pytest.fixture
def studio(monkeypatch, live_key, chat_app):  # noqa: F811
    import main

    mcp_client.invalidate_tool_cache()
    app = _settings_and_mcp()
    app.mount("/", main.app)
    monkeypatch.setattr(main.app.state, "server_port", 8888, raising = False)
    with TestClient(app, **LOCAL) as http:
        studio = Studio(http, live_key)
        login = {"Authorization": f"Bearer {LOGIN}"}
        studio.app = studio.add("Team chat", chat_app[0], headers = login)
        chat_app[1].clear()
        yield studio
    assert LOGIN not in "".join(studio.answers)
    mcp_client.invalidate_tool_cache()


def _text(answer):
    return answer["content"][0]["text"]


def test_an_agent_finds_and_uses_an_app_only_once_it_is_shared(studio):
    assert not APP_TOOLS & studio.listed()
    assert studio.use("read_channel", channel = "eng")["isError"] is True
    shared = studio.edit(shared_with_agents = True)
    assert shared.status_code == 200 and shared.json()["shared_with_agents"] is True
    assert APP_TOOLS <= studio.listed()

    names = studio.tool("find_app_tools")["structuredContent"]
    assert [app["app"] for app in names["apps"]] == ["Team chat"] and names["tools"] == []
    assert "read_channel" in names["apps"][0]["tools"]
    found = studio.tool("find_app_tools", query = "read messages")["structuredContent"]["tools"][0]
    assert (found["app_id"], found["tool"]) == (studio.app, "read_channel")
    assert found["needs_permission"] is False
    assert list(found["input_schema"]["properties"]) == ["channel"]

    answer = studio.use("read_channel", channel = "eng")
    assert answer["structuredContent"] == {"text": "eng: build is green"}
    assert [part["type"] for part in studio.use("get_avatar")["content"]] == ["text", "image"]
    failed = studio.use("get_topic", channel = "old")
    assert failed["isError"] is True and "old is archived" in _text(failed)

    studio.edit(shared_with_agents = False)
    assert not APP_TOOLS & studio.listed()
    assert studio.use("read_channel", channel = "eng")["isError"] is True


def test_a_tool_that_asks_runs_for_an_agent_only_when_set_to_allow(studio, chat_app):
    studio.edit(shared_with_agents = True)
    message = {"channel": "eng", "text": "on it"}
    found = studio.tool("find_app_tools", query = "send_message")["structuredContent"]["tools"][0]
    assert found["needs_permission"] is True
    refused = studio.use("send_message", **message)
    assert refused["isError"] is True and "Set the tool to Allow" in _text(refused)
    assert chat_app[1] == []

    studio.edit(tool_permissions = {"send_message": "allow"})
    assert studio.use("send_message", **message)["structuredContent"] == {"text": "sent"}
    assert chat_app[1] == [("eng", "on it")]

    studio.edit(tool_permissions = {"send_message": "changes", "read_channel": "ask"})
    assert studio.use("send_message", **message)["isError"] is True
    assert studio.use("read_channel", channel = "eng")["isError"] is True
    assert len(chat_app[1]) == 1


def test_only_the_app_itself_shares_and_a_new_address_stops_sharing(studio):
    refused = studio.edit(headers = studio.key, shared_with_agents = True)
    assert refused.status_code == 403 and not APP_TOOLS & studio.listed()
    studio.edit(shared_with_agents = True)
    assert APP_TOOLS <= studio.listed()
    moved = studio.edit(headers = studio.key, url = "https://other.example/mcp")
    assert moved.status_code == 200 and moved.json()["shared_with_agents"] is False
    assert not APP_TOOLS & studio.listed()


def test_a_turned_off_app_or_tool_stays_off_for_agents(studio):
    studio.edit(shared_with_agents = True, disable_tools = ["read_channel"])
    assert studio.use("read_channel", channel = "eng")["isError"] is True
    listed = studio.tool("find_app_tools")["structuredContent"]["apps"][0]["tools"]
    assert "read_channel" not in listed and "get_topic" in listed
    studio.edit(enable_tools = ["read_channel"], is_enabled = False)
    assert not APP_TOOLS & studio.listed()
    assert studio.use("read_channel", channel = "eng")["isError"] is True


@pytest.mark.parametrize(
    "url", ["http://127.0.0.1:8888/mcp/studio-tools", "http://localhost:8888/mcp"]
)
def test_unsloth_itself_cannot_be_shared(studio, url):
    own = studio.add("Unsloth", url)
    assert studio.edit(own, shared_with_agents = True).status_code == 400
    assert not APP_TOOLS & studio.listed()


def test_tools_off_or_paused_also_stops_shared_apps(studio, monkeypatch):
    studio.edit(shared_with_agents = True)
    monkeypatch.setattr(tool_policy, "_tool_policy", False)
    for answer in (studio.use("read_channel", channel = "eng"), studio.tool("find_app_tools")):
        assert answer["isError"] is True and "Tools are disabled" in _text(answer)


def test_another_account_never_reaches_the_owners_app(studio):
    studio.edit(shared_with_agents = True)
    storage.create_initial_user("alice", "account-password", secrets.token_urlsafe(32))
    alice = bearer(storage.create_api_key("alice", name = "agent")[0])
    assert APP_TOOLS <= studio.listed() and not APP_TOOLS & studio.listed(alice)
    refused = studio.use("read_channel", key = alice, channel = "eng")
    assert refused["isError"] is True and "No app with this id" in _text(refused)
