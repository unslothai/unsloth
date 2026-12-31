# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import os
import socket
import subprocess
import sys
import textwrap
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

pytest.importorskip("fastmcp")
pytest.importorskip("uvicorn")
httpx = pytest.importorskip("httpx")

from core.inference import mcp_client
from routes import mcp_servers as routes_mcp

_SERVER = """
import socket
import uvicorn
from fastmcp import FastMCP
from fastmcp.server.auth.providers.in_memory import InMemoryOAuthProvider
from mcp.server.auth.settings import ClientRegistrationOptions

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
sock.listen()
base = f"http://127.0.0.1:{sock.getsockname()[1]}"
auth = InMemoryOAuthProvider(
    base_url=base,
    client_registration_options=ClientRegistrationOptions(enabled=True),
)
mcp = FastMCP("signin", auth=auth)


@mcp.custom_route("/revoke", methods=["POST"])
async def revoke(request):
    from starlette.responses import Response
    auth.access_tokens.clear()
    auth.refresh_tokens.clear()
    return Response(status_code=204)


@mcp.tool
def ping() -> str:
    return "pong"


print(f"URL {base}/mcp", flush=True)
uvicorn.Server(uvicorn.Config(mcp.http_app(), log_level="warning")).run(sockets=[sock])
"""


@pytest.fixture
def oauth_server(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(mcp_client, "_oauth_token_store", None)
    monkeypatch.setattr(webbrowser, "open", lambda *args, **kwargs: False)
    script = tmp_path / "oauth_server.py"
    script.write_text(textwrap.dedent(_SERVER))
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        env = dict(os.environ, PYTHONUNBUFFERED = "1"),
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        text = True,
    )
    line = proc.stdout.readline()
    if not line.startswith("URL "):
        proc.kill()
        pytest.fail(f"OAuth server did not start: {line}{proc.stdout.read()}")
    try:
        yield line.split()[1]
    finally:
        proc.kill()
        proc.wait()


async def _callback_listening(location: str) -> None:
    # The local callback server starts a moment after the link is shared; a person never pastes that fast.
    callback = urlsplit(location)
    for _ in range(100):
        try:
            _, writer = await asyncio.open_connection(callback.hostname, callback.port)
        except OSError:
            await asyncio.sleep(0.1)
            continue
        writer.close()
        return
    pytest.fail("The sign-in callback server never started")


async def _connect_from_another_machine(url: str, paste) -> dict:
    from models.mcp_servers import McpServerTestRequest

    try:
        answer = await asyncio.wait_for(
            routes_mcp.test_mcp_server(
                McpServerTestRequest(url = url, use_oauth = True), current_subject = "u"
            ),
            20,
        )
    except asyncio.TimeoutError:
        pytest.fail("Test connection held the request open while the sign-in waited")
    assert answer.probe_id and not answer.ok

    async with httpx.AsyncClient() as browser:
        signins = await routes_mcp.list_pending_oauth_signins()
        assert [signin["url"] for signin in signins] == [url]
        consent = await browser.get(signins[0]["authorization_url"])
    await _callback_listening(consent.headers["location"])
    await paste(consent.headers["location"])

    probe_id = answer.probe_id
    for _ in range(200):
        answer = await routes_mcp.get_signin_probe(probe_id)
        if not answer.probe_id:
            assert await routes_mcp.get_signin_probe(probe_id) == answer
            return answer
        await asyncio.sleep(0.1)
    pytest.fail("Connection check never finished after the sign-in")


async def _paste(location):
    from models.mcp_servers import McpOauthComplete
    await routes_mcp.complete_pending_oauth_signin(McpOauthComplete(callback_url = location))


def test_test_connection_finishes_with_a_pasted_sign_in(oauth_server):
    answer = asyncio.run(_connect_from_another_machine(oauth_server, _paste))

    assert answer.ok and answer.tool_count == 1
    assert asyncio.run(routes_mcp.list_pending_oauth_signins()) == []


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_reauthorization_reuses_the_registered_callback(oauth_server, monkeypatch, host):
    async def run():
        opened = asyncio.Queue()
        monkeypatch.setattr(webbrowser, "open", opened.put_nowait)

        async def connect():
            return await mcp_client.list_tools_async(
                oauth_server, use_oauth = True, oauth_callback_host = host, timeout = 30
            )

        async with httpx.AsyncClient() as browser:

            async def sign_in():
                task = asyncio.create_task(connect())
                url = await asyncio.wait_for(opened.get(), 20)
                params = parse_qs(urlsplit(url).query)
                redirect = params["redirect_uri"][0]
                await _callback_listening(redirect)
                (await browser.get(url, follow_redirects = True)).raise_for_status()
                assert await task
                return params["client_id"][0], redirect

            revoke = oauth_server.removesuffix("/mcp") + "/revoke"
            client, callback = await sign_in()
            assert await connect() and opened.empty()
            (await browser.post(revoke)).raise_for_status()
            assert await sign_in() == (client, callback)

            (await browser.post(revoke)).raise_for_status()
            with socket.create_server((host, urlsplit(callback).port)):
                new_client, new_callback = await sign_in()
            assert new_client != client
            assert new_callback != callback

    asyncio.run(run())


def test_concurrent_signins_do_not_claim_the_same_callback(oauth_server, monkeypatch):
    from fastmcp.client.auth import OAuth
    from mcp.shared.auth import OAuthClientInformationFull

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def before_listener(auth):
            if auth is first:
                started.set()
                await release.wait()
            return auth.redirect_port

        monkeypatch.setattr(OAuth, "_perform_authorization", before_listener)
        with socket.create_server(("127.0.0.1", 0)) as sock:
            port = sock.getsockname()[1]
            first, second = (mcp_client._oauth(oauth_server) for _ in range(2))
        await first.token_storage_adapter.set_client_info(
            OAuthClientInformationFull(
                client_id = "client", redirect_uris = [f"http://127.0.0.1:{port}/callback"]
            )
        )
        await first._initialize()
        await second._initialize()
        task = asyncio.create_task(first._perform_authorization())
        await asyncio.wait_for(started.wait(), 5)
        other = await second._perform_authorization()
        release.set()
        assert await task == port
        assert other != port

    asyncio.run(run())


def test_only_the_sign_in_callback_is_accepted(oauth_server):
    from fastapi import HTTPException

    async def paste_elsewhere(location):
        query = location.split("?", 1)[1]
        for wrong in (
            f"http://169.254.169.254/latest?{query}",
            location.replace("state=", "state=x"),
        ):
            with pytest.raises(HTTPException) as refused:
                await _paste(wrong)
            assert refused.value.status_code == 400
        await _paste(location)

    answer = asyncio.run(_connect_from_another_machine(oauth_server, paste_elsewhere))

    assert answer.ok and answer.tool_count == 1


def test_api_key_callers_never_start_a_sign_in(oauth_server, monkeypatch):
    from models.mcp_servers import McpServerTestRequest
    from storage import mcp_servers_db
    from utils.account_context import OWNER, arun_as, as_api_caller

    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append(url) or False)
    monkeypatch.setattr(mcp_servers_db, "_schema_ready", set())
    mcp_servers_db.create_server(id = "app", display_name = "App", url = oauth_server, use_oauth = True)
    key = {"current_subject": "u", "via_api_key": True}

    async def from_an_api_key():
        answers = [
            await routes_mcp.test_mcp_server(
                McpServerTestRequest(url = oauth_server, use_oauth = True), **key
            ),
            await routes_mcp.refresh_mcp_server_tools("app", **key),
        ]
        assert all(answer.sign_in_required and not answer.probe_id for answer in answers)
        await asyncio.wait_for(routes_mcp.list_research_search_tools(**key), 20)
        assert await routes_mcp.list_pending_oauth_signins() == []

    asyncio.run(arun_as(as_api_caller(OWNER), from_an_api_key()))
    assert opened == []
