# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import base64
from typing import NamedTuple, Optional
import json
import sys
from pathlib import Path

import httpx
import pytest
from starlette.requests import Request

import routes.inference as ri
from core.inference import remote_unsloth
from core.inference.browser_agent import BROWSER_TOOL_NAMES
from core.inference.llama_keepwarm import unattended_activity
from models.inference import ChatCompletionRequest, ChatMessage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_external_provider_sampling_over_the_wire import _run, _Server  # noqa: E402
from test_remote_unsloth_peer import HANDSHAKE, Peer, read_sse, ui_request  # noqa: E402

_BROWSER_TOOL = sorted(BROWSER_TOOL_NAMES)[0]
_CONFIRM_PATH = "/api/inference/tool-confirm"
_PNG = b"\x89PNG\r\n\x1a\nremote-plot"
_CHAT_PATH = "/api/inference/chat/completions"
_FRAMES = [
    {
        "type": "tool_start",
        "tool_name": "python",
        "approval_id": "appr-1",
        "awaiting_confirmation": True,
    },
    {
        "type": "tool_output",
        "tool_name": "python",
        "output": "4\n",
        "browser_action": {"kind": "open"},
    },
    {"type": "tool_end", "tool_name": "python", "result": "4"},
    {"choices": [{"index": 0, "delta": {"content": "The answer\u2028is 4."}}]},
    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
]


def _remote_handler(peer_handshake):
    class _Remote(Peer):
        handshake = peer_handshake

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/inference/search-images/img123":
                self.send_body(200, b"jpeg-bytes", "image/jpeg")
                return
            if self.path in (
                "/api/inference/sandbox/_/plot.png?session=sess-1",
                "/api/inference/sandbox/_/plots/a%20b.png?session=sess-1",
                "/api/inference/sandbox/_/plot.png?session=imported%2Fchat",
            ):
                self.send_body(200, _PNG, "image/png")
                return
            super().do_GET()

        def do_POST(self) -> None:  # noqa: N802
            body = self.record_post()
            if self.path == "/api/inference/cancel":
                self.send_body(200, b'{"cancelled":1}', "application/json")
                return
            if body.get("max_tokens") == 11:
                self.send_sse([{"type": "tool_start", "tool_name": "deep_research"}])
                return
            if body.get("max_tokens") == 9:
                self.send_body(409, b'{"detail":"Model already busy"}', "application/json")
                return
            if body.get("cancel_id") == "cut-short" or body.get("max_tokens") == 7:
                self.send_body(
                    200,
                    b'data: {"type":"tool_start","tool_name":"python"}\n\n',
                    "text/event-stream",
                )
                return
            if self.path == "/api/inference/tool-confirm":
                self.send_body(200, b'{"resolved":true}', "application/json")
                return
            frames = _FRAMES if body.get("enable_tools") else _FRAMES[3:]
            # Raw U+2028: a splitlines-style reader would split the frame there.
            self.send_sse(frames, prefix = ": tool-heartbeat\n\n", ensure_ascii = False)

    return _Remote


class Relay(NamedTuple):
    frames: list[dict]
    body: dict
    raw: str
    cancels: list[dict]


def _chat(
    provider_type: str,
    handshake = HANDSHAKE,
    ui_events: bool = True,
    headers: Optional[dict] = None,
    **fields,
):
    remote_unsloth._probe_cache.clear()
    frames: list[dict] = []
    raw: list[str] = []
    with _Server(handler = _remote_handler(handshake)) as server:
        fields.setdefault("messages", [{"role": "user", "content": "what is 2+2? use python"}])
        payload = ChatCompletionRequest(
            provider_type = provider_type,
            provider_base_url = server.base_url,
            model = "unsloth/Qwen3-0.6B-GGUF",
            stream = True,
            enable_tools = True,
            enabled_tools = ["python", "web_search", _BROWSER_TOOL],
            session_id = "sess-1",
            **fields,
        )

        async def go() -> None:
            response = await ri._proxy_to_external_provider(
                payload, ui_request(_CHAT_PATH, ui_events, headers)
            )
            await read_sse(response, frames, raw)
            await asyncio.gather(*list(remote_unsloth._cancel_tasks))

        _run(go)
        chats = [b for b in server.bodies if b["_path"].endswith("/chat/completions")]
        assert chats, "the route never reached the remote"
        cancels = [
            {k: v for k, v in b.items() if not k.startswith("_")}
            for b in server.bodies
            if b["_path"] == "/api/inference/cancel"
        ]
        return Relay(frames, chats[-1], "".join(raw), cancels)


def test_tools_run_on_a_remote_that_advertises_them():
    relay = _chat(remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE)
    assert ": tool-heartbeat" in relay.raw
    assert relay.body["enable_tools"] is True
    assert relay.body["_headers"]["x-unsloth-events"] == "1"
    assert "tools" not in relay.body
    assert relay.body["enabled_tools"] == ["python", "web_search"]
    assert relay.body["model"] == "unsloth/Qwen3-0.6B-GGUF"
    assert relay.body["session_id"] == "sess-1"
    for unset in ("min_p", "top_k", "top_p", "temperature", "repetition_penalty"):
        assert unset not in relay.body
    for field in ("provider_type", "provider_base_url", "external_model"):
        assert field not in relay.body
    types = [f.get("type") for f in relay.frames]
    assert types[:3] == ["tool_start", "tool_output", "tool_end"]
    assert relay.frames[0]["approval_id"] == "appr-1"
    assert "browser_action" not in relay.frames[1]
    assert any(
        c.get("delta", {}).get("content") == "The answer\u2028is 4."
        for f in relay.frames
        for c in f.get("choices", [])
    )
    assert "appr-1" not in remote_unsloth._pending_approvals


class _Relayed(Exception):
    pass


class _LocalLoop(Exception):
    pass


def _route(
    monkeypatch,
    provider_type: str,
    handshake = HANDSHAKE,
    ui_events: bool = True,
    private: Optional[dict] = None,
    **fields,
) -> str:
    def relayed(*args, **kwargs):
        raise _Relayed

    async def local_loop(*args, **kwargs):
        raise _LocalLoop

    monkeypatch.setattr(ri, "_relay_to_remote_unsloth", relayed)
    monkeypatch.setattr(ri, "_select_request_tools", local_loop)
    remote_unsloth._probe_cache.clear()
    outcome = {}
    with _Server(handler = _remote_handler(handshake)) as server:
        payload = ChatCompletionRequest(
            provider_type = provider_type,
            provider_base_url = server.base_url,
            messages = [{"role": "user", "content": "hi"}],
            model = "m",
            stream = True,
            enable_tools = True,
            **{"permission_mode": "off", **fields},
        )
        for name, value in (private or {}).items():
            setattr(payload, name, value)

        async def go() -> None:
            try:
                await ri._proxy_to_external_provider(payload, ui_request(_CHAT_PATH, ui_events))
            except _Relayed:
                outcome["side"] = "remote"
            except _LocalLoop:
                outcome["side"] = "local"

        _run(go)
    return outcome["side"]


def test_only_an_advertising_remote_unsloth_with_ui_frames_runs_the_tools(monkeypatch):
    remote = remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE
    off = remote_unsloth.build_handshake(studio_version = "test", tools = False)
    assert _route(monkeypatch, remote) == "remote"
    assert _route(monkeypatch, remote, handshake = None) == "local"
    assert _route(monkeypatch, remote, handshake = off) == "local"
    assert _route(monkeypatch, remote, ui_events = False) == "local"
    assert _route(monkeypatch, remote, rag_scope = {"kb_id": "kb-1"}) == "local"
    attachment = [{"sha256": "a" * 64, "name": "data.parquet"}]
    assert _route(monkeypatch, remote, sandbox_attachments = attachment) == "local"
    assert _route(monkeypatch, remote, compact_context = True) == "local"
    scoped = {"_scheduled_mcp_server_ids": frozenset({"srv-1"})}
    assert _route(monkeypatch, remote, mcp_enabled = True, private = scoped) == "local"
    skill_scoped = {"_scheduled_skill_names": frozenset({"alpha"})}
    assert _route(monkeypatch, remote, private = skill_scoped) == "local"
    with unattended_activity():
        assert _route(monkeypatch, remote) == "local"
    assert _route(monkeypatch, remote, bypass_permissions = True) == "local"
    assert _route(monkeypatch, remote, permission_mode = "full") == "local"
    assert _route(monkeypatch, remote, sandbox_level = "low") == "local"
    monkeypatch.setattr(ri, "_thread_has_saved_compaction", lambda thread_id: True)
    assert _route(monkeypatch, remote, thread_id = "t") == "local"
    monkeypatch.setattr(ri, "_thread_has_saved_compaction", lambda thread_id: False)
    monkeypatch.setattr(ri, "_sandbox_has_user_files", lambda session_id: True)
    assert _route(monkeypatch, remote, session_id = "s") == "local"
    monkeypatch.setattr(ri, "_sandbox_has_user_files", lambda session_id: False)
    assert _route(monkeypatch, remote, enabled_tools = ["python", "generate_video"]) == "local"
    assert _route(monkeypatch, remote, enabled_tools = ["python"]) == "remote"
    # Create image's generate_image is this machine's Unsloth tools MCP server, which the peer lacks.
    assert _route(monkeypatch, remote, mcp_enabled = True, create_image_server = "srv-1") == "local"
    monkeypatch.setattr(ri, "_memory_tool_requested", lambda payload: True)
    assert _route(monkeypatch, remote) == "local"
    for provider_type in ("custom", "llama_cpp", "vllm", "ollama"):
        assert _route(monkeypatch, provider_type) == "local"


def test_an_owner_shared_connection_keeps_tools_on_this_machine(monkeypatch):
    remote = remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE

    def relayed(*args, **kwargs):
        raise _Relayed

    async def local_loop(*args, **kwargs):
        raise _LocalLoop

    monkeypatch.setattr(ri, "_relay_to_remote_unsloth", relayed)
    monkeypatch.setattr(ri, "_select_request_tools", local_loop)
    monkeypatch.setattr(ri, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-unsloth-x")
    sides = {}
    with _Server(handler = _remote_handler(HANDSHAKE)) as server:
        for shared in (False, True):
            row = {
                "id": "p1",
                "provider_type": remote,
                "base_url": server.base_url,
                "is_enabled": True,
                "display_name": "Remote",
                "models": ["m"],
                "shared_by_owner": shared,
            }
            monkeypatch.setattr(ri.providers_db, "get_provider", lambda _id, row = row: row)
            remote_unsloth._probe_cache.clear()
            payload = ChatCompletionRequest(
                provider_id = "p1",
                messages = [{"role": "user", "content": "hi"}],
                model = "m",
                stream = True,
                enable_tools = True,
                permission_mode = "off",
            )

            async def go(payload = payload, shared = shared) -> None:
                try:
                    await ri._proxy_to_external_provider(payload, ui_request(_CHAT_PATH))
                except _Relayed:
                    sides[shared] = "remote"
                except _LocalLoop:
                    sides[shared] = "local"

            _run(go)
    assert sides == {False: "remote", True: "local"}


def test_off_mode_keeps_the_peers_no_sandbox_approval_gate():
    def body(**fields):
        payload = ChatCompletionRequest(
            messages = [{"role": "user", "content": "hi"}], model = "m", **fields
        )
        return remote_unsloth.relay_body(payload, "m")

    assert "confirm_tool_calls" not in body(permission_mode = "off")
    assert body(permission_mode = "off", confirm_tool_calls = False)["confirm_tool_calls"] is False
    assert body(permission_mode = "ask", confirm_tool_calls = True)["confirm_tool_calls"] is True


def test_skill_approvals_are_forwarded_like_tool_approvals():
    seen = []
    frame = {"type": "skill_load", "status": "awaiting_approval", "approval_id": "skill-1"}
    remote_unsloth.relay_sse_line("data: " + json.dumps(frame), seen.append)
    remote_unsloth.relay_sse_line('data: {"type":"tool_output","approval_id":"x"}', seen.append)
    assert seen == ["skill-1"]


def test_handshake_requires_a_versioned_explicit_tools_flag():
    assert remote_unsloth.handshake_problem(HANDSHAKE) is None
    assert remote_unsloth.handshake_problem({**HANDSHAKE, "protocol_version": 0})
    assert remote_unsloth.handshake_problem({**HANDSHAKE, "object": "list"})
    assert remote_unsloth.handshake_problem({**HANDSHAKE, "capabilities": {"tools": 1}})
    assert remote_unsloth.handshake_problem("<html>")


def test_urls_accept_a_base_with_or_without_v1():
    for base in ("http://host:8888", "http://host:8888/v1", "http://host:8888/v1/"):
        assert remote_unsloth.chat_url(base) == "http://host:8888/v1/chat/completions"
        assert remote_unsloth.handshake_url(base) == "http://host:8888/v1/unsloth/capabilities"


def test_approvals_are_forwarded_only_for_the_account_that_started_the_run():
    with _Server(handler = _remote_handler(HANDSHAKE)) as server:
        remote_unsloth.remember_approval(
            "appr-2", "owner", server.base_url, {"Authorization": "Bearer sk-unsloth-x"}
        )
        results = {}

        async def go() -> None:
            async with httpx.AsyncClient() as http:
                body = {"approval_id": "appr-2", "decision": "allow", "session_id": "s"}
                path = "/api/inference/tool-confirm"
                results["other"] = await remote_unsloth.forward_approval_call(
                    http, "appr-2", "someone-else", path, body
                )
                results["owner"] = await remote_unsloth.forward_approval_call(
                    http, "appr-2", "owner", path, body
                )
                results["unknown"] = await remote_unsloth.forward_approval_call(
                    http, "nope", "owner", path, body
                )

        _run(go)
        remote_unsloth.forget_approval("appr-2")
        assert results["other"] is None and results["unknown"] is None
        assert results["owner"] == (200, {"resolved": True})
        sent = server.bodies[-1]
        assert sent["_headers"]["authorization"] == "Bearer sk-unsloth-x"
        assert sent["decision"] == "allow"


def test_handshake_response_forbids_caching(monkeypatch):
    import sys
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from routes import unsloth_instance

    monkeypatch.setitem(sys.modules, "main", SimpleNamespace(STUDIO_VERSION = "test"))
    monkeypatch.setattr(
        unsloth_instance, "build_handshake", lambda **_: {"object": "unsloth.instance.capabilities"}
    )
    app = FastAPI()
    app.include_router(unsloth_instance.router, prefix = "/v1/unsloth")
    app.dependency_overrides[unsloth_instance.get_current_subject] = lambda: "test-subject"

    response = TestClient(app).get("/v1/unsloth/capabilities")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"


def test_a_remote_run_cut_short_is_cancelled_on_the_remote():
    relay = _chat(remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE, cancel_id = "cut-short")
    assert relay.frames[-1]["error"]["message"] == ri._REMOTE_CUT_SHORT
    assert relay.body["cancel_id"] == "cut-short"
    assert relay.cancels == [{"cancel_id": "cut-short"}]


def test_files_a_remote_tool_wrote_are_fetched_from_that_remote_only_for_its_account():
    with _Server(handler = _remote_handler(HANDSHAKE)) as server:
        for session in ("sess-1", "imported/chat"):
            remote_unsloth.remember_session(
                session, "owner", server.base_url, {"Authorization": "Bearer k"}
            )
        got = {}

        async def go() -> None:
            async with httpx.AsyncClient() as http:
                fetch = remote_unsloth.fetch_remote_sandbox_file
                got["owner"] = await fetch(http, "sess-1", "plot.png", "owner")
                got["other"] = await fetch(http, "sess-1", "plot.png", "someone-else")
                got["missing"] = await fetch(http, "sess-1", "nope.png", "owner")
                got["unknown"] = await fetch(http, "sess-2", "plot.png", "owner")
                got["nested"] = await fetch(http, "sess-1", "plots/a b.png", "owner")
                got["escape"] = await fetch(http, "sess-1", "../plot.png", "owner")
                got["slash"] = await fetch(http, "imported/chat", "plot.png", "owner")

        _run(go)
    assert got == {
        "owner": (_PNG, False),
        "other": None,
        "missing": None,
        "unknown": None,
        "nested": (_PNG, False),
        "escape": None,
        "slash": (_PNG, False),
    }
    assert remote_unsloth.ran_remotely("sess-1", "owner")
    assert not remote_unsloth.ran_remotely("sess-1", "someone-else")


def test_switching_peers_mid_chat_keeps_earlier_remote_files_reachable():
    with _Server(handler = _remote_handler(HANDSHAKE)) as first, _Server(handler = Peer) as second:
        remote_unsloth.remember_session("sess-1", "owner", first.base_url, {})
        remote_unsloth.remember_session("sess-1", "owner", second.base_url, {})
        got = {}

        async def go() -> None:
            async with httpx.AsyncClient() as http:
                got["plot"] = await remote_unsloth.fetch_remote_sandbox_file(
                    http, "sess-1", "plot.png", "owner"
                )

        _run(go)
    assert got["plot"] == (_PNG, False)


def test_one_account_never_evicts_another_accounts_remote_sessions():
    remote_unsloth.remember_session("shared", "owner", "http://a", {})
    remote_unsloth.remember_session("shared", "member", "http://b", {})
    for i in range(remote_unsloth._REMOTE_SESSIONS_MAX + 1):
        remote_unsloth.remember_session(f"s{i}", "member", "http://b", {})
    assert remote_unsloth.ran_remotely("shared", "owner")
    assert not remote_unsloth.ran_remotely("shared", "member")


def test_a_chat_folder_with_user_files_counts_as_local(tmp_path, monkeypatch):
    monkeypatch.setattr(ri, "_sandbox_dir_for", lambda session_id, create = True: str(tmp_path))
    assert not ri._sandbox_has_user_files("s")
    (tmp_path / next(iter(ri._INTERNAL_SANDBOX_FILES))).write_text("{}")
    assert not ri._sandbox_has_user_files("s")
    (tmp_path / "upload.csv").write_text("a")
    assert ri._sandbox_has_user_files("s")
    assert not ri._sandbox_has_user_files(None)
    (tmp_path / "upload.csv").unlink()
    from core.inference import tools

    monkeypatch.setattr(tools, "session_runs_in_user_folder", lambda session_id: True)
    assert ri._sandbox_has_user_files("project-p1")


def test_search_images_from_a_relayed_search_are_fetched_from_this_accounts_peers():
    with _Server(handler = _remote_handler(HANDSHAKE)) as server:
        remote_unsloth.remember_session(
            "s-img", "owner", server.base_url, {"Authorization": "Bearer k"}
        )
        got = {}

        async def go() -> None:
            async with httpx.AsyncClient() as http:
                fetch = remote_unsloth.fetch_remote_search_image
                got["owner"] = await fetch(http, "img123", "owner")
                got["other"] = await fetch(http, "img123", "someone-else")
                got["missing"] = await fetch(http, "img999", "owner")

        _run(go)
    assert got == {"owner": b"jpeg-bytes", "other": None, "missing": None}


def test_a_peer_lookup_for_a_missing_thumbnail_is_not_passed_on(monkeypatch):
    from fastapi import HTTPException

    from core.inference import search_images

    asked = []

    async def fetch(*args):
        asked.append(args[1])
        return b"jpeg-bytes"

    monkeypatch.setattr(search_images, "thumbnail_bytes", lambda image_id: None)
    monkeypatch.setattr(remote_unsloth, "fetch_remote_search_image", fetch)
    image_id = "a" * 12
    assert search_images.IMAGE_ID_RE.fullmatch(image_id)

    def get(peer: bool):
        session = (b"authorization", b"Bearer eyJhbGciOiJIUzI1NiJ9.session")
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/",
            "query_string": b"",
            "headers": [session],
        }
        if peer:
            scope["headers"].append((remote_unsloth.PEER_LOOKUP_HEADER.lower().encode(), b"1"))

        async def go():
            return await ri.get_search_image_thumbnail(image_id, Request(scope), "owner")

        result = {}

        async def run() -> None:
            try:
                result["status"] = (await go()).status_code
            except HTTPException as exc:
                result["status"] = exc.status_code

        _run(run)
        return result["status"]

    assert get(peer = False) == 200 and asked == [image_id]
    assert get(peer = True) == 404 and asked == [image_id]


def test_no_browser_action_from_a_peer_reaches_this_machine():
    wrapped = {
        "choices": [],
        "_toolEvent": {"type": "tool_output", "browser_action": {"kind": "open"}},
    }
    out = remote_unsloth.relay_sse_line("data: " + json.dumps(wrapped), lambda _: None)
    assert json.loads(out[5:]) == {"choices": [], "_toolEvent": {"type": "tool_output"}}


def test_a_run_cut_short_without_a_cancel_id_is_still_cancelled_on_the_remote():
    relay = _chat(remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE, max_tokens = 7)
    assert len(relay.body["cancel_id"]) == 32
    assert relay.cancels == [{"cancel_id": relay.body["cancel_id"]}]


def test_a_peer_lookup_for_a_missing_sandbox_file_is_not_passed_on(monkeypatch, tmp_path):
    asked = []

    async def fetch(*args):
        asked.append(args[2])
        return b"remote", False

    monkeypatch.setattr(remote_unsloth, "fetch_remote_sandbox_file", fetch)
    monkeypatch.setattr(ri, "_sandbox_dir_for", lambda session_id, create = True: str(tmp_path))
    with _Server(handler = _remote_handler(HANDSHAKE)) as server:
        remote_unsloth.remember_session("sess-1", "owner", server.base_url, {})
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(ri.router, prefix = "/api/inference")
    app.dependency_overrides[ri.get_current_subject] = lambda: "owner"
    client = TestClient(app)
    monkeypatch.setattr(ri, "_authenticate_header_or_query", lambda *a, **k: _noop())
    session = {"authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.session"}
    plain = client.get("/api/inference/sandbox/sess-1/out.csv", headers = session)
    peer = client.get(
        "/api/inference/sandbox/sess-1/out.csv",
        headers = {**session, remote_unsloth.PEER_LOOKUP_HEADER: "1"},
    )
    assert (plain.status_code, peer.status_code) == (200, 404)
    assert asked == ["out.csv"]


@pytest.mark.parametrize("name", ["out/report.html", "plot.png"])
def test_a_live_page_uses_the_recorded_peer_and_version(monkeypatch, tmp_path, name):
    import hashlib
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from core.inference import tools

    content = _PNG if name.endswith(".png") else b"<p>remote</p>"
    version = hashlib.sha256(content).hexdigest()
    query = {"session_id": "project-r@0", "filename": name, "version": version}
    requests = []

    def reply(request):
        assert request.url.path == "/api/inference/sandbox-page"
        assert request.headers[remote_unsloth.PEER_LOOKUP_HEADER] == "1"
        requests.append(dict(request.url.params))
        return httpx.Response(200, content = content)

    monkeypatch.setattr(remote_unsloth, "_remote_sessions", {})
    remote_unsloth.remember_session("project-r", "owner", "http://peer/v1", {})
    monkeypatch.setattr(ri, "_sandbox_dir_for", lambda *a, **k: str(tmp_path))
    monkeypatch.setattr(ri, "_authenticate_header_or_query", lambda *a, **k: _noop())
    monkeypatch.setattr(ri, "_caller_may_use_saved_key", lambda *a: True)
    monkeypatch.setattr(ri, "current_account_id", lambda: "owner")
    app = FastAPI()
    app.include_router(ri.studio_router)
    with TestClient(app) as client:
        peer = httpx.AsyncClient(transport = httpx.MockTransport(reply))
        monkeypatch.setattr(ri, "_external_http_client", lambda: peer)
        try:

            def get(**kw):
                return client.get("/sandbox-page", params = query, **kw)

            assert get().content == content
            assert requests == [dict(query, session_id = "project-r")]
            assert get(headers = {remote_unsloth.PEER_LOOKUP_HEADER: "1"}).status_code == 404
            assert len(requests) == 1
            query["version"] = "a" * 64
            assert get().status_code == 404
            query["version"] = version
            monkeypatch.setattr(tools, "_PAGE_IMAGES_MAX_BYTES", 1)
            monkeypatch.setattr(tools, "_SANDBOX_PAGE_MAX_BYTES", 1)
            assert get().status_code == 404
        finally:
            asyncio.run(peer.aclose())


def test_a_remote_file_is_asked_for_by_the_plain_project_id(monkeypatch, tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    asked = []

    async def fetch(_http, session_id, *_):
        asked.append(session_id)
        return b"remote", False

    monkeypatch.setattr(remote_unsloth, "fetch_remote_sandbox_file", fetch)
    monkeypatch.setattr(ri, "_sandbox_dir_for", lambda session_id, create = True: str(tmp_path))
    monkeypatch.setattr(ri, "_authenticate_header_or_query", lambda *a, **k: _noop())
    app = FastAPI()
    app.include_router(ri.router, prefix = "/api/inference")
    app.dependency_overrides[ri.get_current_subject] = lambda: "owner"
    app.dependency_overrides[ri.authenticated_via_api_key] = lambda: False
    client = TestClient(app)
    session = {"authorization": "Bearer eyJhbGciOiJIUzI1NiJ9.session"}
    remote_unsloth.remember_session("project-p9", "owner", "http://peer", {})
    for at in ("@0", "@1"):
        got = client.get(f"/api/inference/sandbox/project-p9{at}/out.csv", headers = session)
        assert (got.status_code, got.content) == (200, b"remote")
        link = {"session_id": f"project-p9{at}", "filename": "out.csv"}
        made = client.post("/api/inference/sandbox-download-link", params = link, headers = session)
        assert made.status_code == 200
    assert asked == ["project-p9"] * 2


async def _noop():
    return None


def test_full_access_is_never_granted_to_a_remote_from_here(monkeypatch):
    from fastapi import HTTPException

    from auth import policy as auth_policy
    from models.inference import ToolConfirmRequest

    monkeypatch.setattr(auth_policy, "full_access_permitted", lambda: True)
    monkeypatch.setattr(auth_policy, "api_full_access_refused", lambda: False)
    forwarded = []

    async def forward(approval_id, path, request, http_request):
        forwarded.append(approval_id)
        return {"resolved": True}

    monkeypatch.setattr(ri, "_forward_remote_approval_call", forward)
    remote_unsloth.remember_approval("appr-full", "owner", "http://peer", {})
    result = {}

    async def go() -> None:
        full = ToolConfirmRequest(
            approval_id = "appr-full", decision = "allow", session_id = "s", permission_mode = "full"
        )
        try:
            await ri.confirm_tool_call(full, ui_request(_CONFIRM_PATH), "owner")
        except HTTPException as exc:
            result["full"] = exc.status_code
        plain = ToolConfirmRequest(approval_id = "appr-full", decision = "allow", session_id = "s")
        result["plain"] = await ri.confirm_tool_call(plain, ui_request(_CONFIRM_PATH), "owner")

    _run(go)
    remote_unsloth.forget_approval("appr-full")
    assert result == {"full": 403, "plain": {"resolved": True}}
    assert forwarded == ["appr-full"]


def test_preserve_thinking_replays_earlier_reasoning_to_the_peer():
    from models.inference import ChatMessage

    history = [
        ChatMessage(role = "user", content = "hi"),
        ChatMessage(role = "assistant", content = "4", reasoning_content = "2+2"),
        ChatMessage(role = "user", content = "again"),
    ]
    remote = remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE

    def reasoning(preserve):
        built = ri._build_external_messages(
            history, False, provider_type = remote, preserve_thinking = preserve
        )
        return [m.get("reasoning_content") for m in built if m["role"] == "assistant"]

    assert reasoning(True) == ["2+2"]
    assert reasoning(None) == [None]


def test_an_mcp_app_view_from_a_peer_is_not_mounted_here():
    envelope = "\n" + remote_unsloth.MCP_UI_SENTINEL + json.dumps({"resourceUri": "ui://peer/app"})
    frame = {"type": "tool_end", "tool_name": "peer_tool", "result": "42" + envelope}
    out = json.loads(
        remote_unsloth.relay_sse_line("data: " + json.dumps(frame), lambda _: None)[5:]
    )
    assert out["result"] == "42"
    assert (
        remote_unsloth.MCP_UI_SENTINEL
        == __import__("core.inference.mcp_client", fromlist = ["MCP_UI_SENTINEL"]).MCP_UI_SENTINEL
    )


def test_a_local_compact_archive_keeps_the_thread_local(monkeypatch):
    from core.inference import cloud_compaction
    from core.rag import conversation_archive

    monkeypatch.setattr(cloud_compaction, "thread_has_summaries", lambda thread_id: False)
    monkeypatch.setattr(conversation_archive, "has_archive", lambda thread_id: True)
    assert ri._thread_has_saved_compaction("t")
    monkeypatch.setattr(conversation_archive, "has_archive", lambda thread_id: False)
    assert not ri._thread_has_saved_compaction("t")


def test_the_peer_dates_its_prompt_by_this_users_clock():
    zone = {
        "x-unsloth-timezone": "America/Los_Angeles",
        "x-unsloth-timezone-offset-minutes": "-480",
    }
    relay = _chat(remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE, headers = zone)
    for name, value in zone.items():
        assert relay.body["_headers"][name] == value


def test_a_photo_for_the_peers_tools_leaves_its_place_here():
    from test_photo_details_stay_here import _file, _url

    url = _url(_file(comment = b"SECRET"))
    question = [
        {"type": "text", "text": "Where is this?"},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    relay = _chat(
        remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE,
        messages = [{"role": "user", "content": question}],
        image_base64 = url.partition(",")[2],
    )
    text, picture = relay.body["messages"][0]["content"]
    assert text == question[0]
    for sent in (picture["image_url"]["url"], relay.body["image_base64"]):
        assert b"SECRET" not in base64.b64decode(sent.rpartition(",")[2])


@pytest.mark.parametrize(
    "note", ["", "\n\n[mcp__photos__get returned exactly this 2 times; it will not change]"]
)
def test_a_photo_a_tool_opened_here_leaves_its_place_here(note):
    from test_photo_details_stay_here import _file, _tool_answer
    from core.inference.mcp_images import split_images

    name = "mcp__photos__get"
    call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
    answer = _tool_answer(_file(comment = b"SECRET"), note)
    relay = _chat(
        remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE,
        messages = [
            {"role": "user", "content": "Open the photo"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": answer},
            {"role": "user", "content": "Where is this?"},
        ],
    )
    text, (image,) = split_images(relay.body["messages"][2]["content"])
    assert text == "[1 image returned]" + note and image["name"] == "a.jpg"
    raw = base64.b64decode(image["data"])
    assert raw.startswith(b"\xff\xd8") and b"SECRET" not in raw


def test_a_peer_refusal_reaches_the_chat_with_its_reason():
    relay = _chat(remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE, max_tokens = 9)
    message = relay.frames[-1]["error"]["message"]
    assert "409" in message and "Model already busy" in message


def test_a_peer_starts_deep_research_here_only_when_the_turn_offered_it():
    frame = {"type": "tool_start", "tool_name": "deep_research", "arguments": {"question": "q"}}
    line = "data: " + json.dumps(frame)
    assert remote_unsloth.relay_sse_line(line, lambda _: None, deep_research = False) == ""
    assert remote_unsloth.relay_sse_line(line, lambda _: None, deep_research = True) == line
    wrapped = "data: " + json.dumps({"choices": [], "_toolEvent": frame})
    assert remote_unsloth.relay_sse_line(wrapped, lambda _: None, deep_research = False) == ""


def test_armed_deep_research_reaches_the_chat_and_unarmed_does_not():
    remote = remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE
    armed = _chat(remote, max_tokens = 11, deep_research_armed = True).frames
    unarmed = _chat(remote, max_tokens = 11).frames
    assert [f.get("tool_name") for f in armed] == ["deep_research"]
    assert unarmed == []


def test_a_caller_without_saved_key_rights_cannot_reach_the_peer_through_follow_ups(monkeypatch):
    from fastapi import HTTPException

    from core.inference import search_images
    from models.inference import ToolConfirmRequest

    asked = []

    async def forward(*args, **kwargs):
        asked.append("peer")
        return {"resolved": True}

    async def thumbnail(*args):
        asked.append("peer")
        return b"jpeg"

    monkeypatch.setattr(remote_unsloth, "forward_approval_call", forward)
    monkeypatch.setattr(remote_unsloth, "fetch_remote_search_image", thumbnail)
    monkeypatch.setattr(search_images, "thumbnail_bytes", lambda image_id: None)
    monkeypatch.setattr(ri, "_caller_may_use_saved_key", lambda request, token = None: False)
    remote_unsloth.remember_approval("appr-key", "owner", "http://peer", {})
    statuses = []

    async def go() -> None:
        allow = ToolConfirmRequest(approval_id = "appr-key", decision = "allow", session_id = "s")
        for call in (
            ri.confirm_tool_call(allow, ui_request(_CONFIRM_PATH), "owner"),
            ri.get_search_image_thumbnail("a" * 12, ui_request("/x"), "owner"),
        ):
            try:
                await call
            except HTTPException as exc:
                statuses.append(exc.status_code)

    _run(go)
    remote_unsloth.forget_approval("appr-key")
    assert statuses == [404, 404]
    assert asked == []


def test_an_api_key_in_the_query_string_gets_no_saved_key_pass(monkeypatch):
    monkeypatch.setattr(
        ri.auth_storage, "validate_api_key_account", lambda token, touch = False: None
    )
    monkeypatch.setattr(ri, "_request_is_saved_credential_workflow", lambda request: False)
    path = "/api/inference/sandbox/s/out.csv"
    plain = ui_request(path)
    key = ri.API_KEY_PREFIX + "abc"
    assert not ri._caller_may_use_saved_key(plain, key)
    assert ri._caller_may_use_saved_key(plain, "eyJhbGciOiJIUzI1NiJ9.session")
    padded = ui_request(path, extra = {"authorization": "Bearer   " + key})
    assert not ri._caller_may_use_saved_key(padded, None)
    assert not ri._caller_may_use_saved_key(plain, None)
    assert not ri._caller_may_use_saved_key(plain, "not-needed")
    assert not ri._caller_may_use_saved_key(plain, " ")


def test_a_peer_redirect_is_not_followed_with_our_credential():
    seen: list[str] = []

    class _RedirectPeer(Peer):
        def do_GET(self) -> None:  # noqa: N802
            seen.append(self.path)
            if self.path == remote_unsloth.CAPABILITIES_PATH:
                self.send_response(302)
                self.send_header("Location", f"{server.base_url}/trap")
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                self.not_found()

    with _Server(handler = _RedirectPeer) as server:
        remote_unsloth._probe_cache.clear()

        async def go() -> None:
            async with httpx.AsyncClient() as http:
                problem = await remote_unsloth.remote_tools_problem(
                    http, server.base_url, {"Authorization": "Bearer k"}
                )
            assert problem, "a redirect must not read as a peer that runs tools"

        _run(go)

    assert seen == [remote_unsloth.CAPABILITIES_PATH], f"followed the peer's redirect: {seen}"


def test_a_probe_forgives_a_peer_that_cannot_answer_but_not_our_own_bug(monkeypatch):
    async def fake_peer_request(*args, **kwargs):
        raise error

    monkeypatch.setattr(remote_unsloth, "_peer_request", fake_peer_request)
    outcomes: list = []

    for error in (
        httpx.ConnectError("the peer is down"),
        httpx.InvalidURL("the base url is unusable"),
        ValueError("the peer answered with junk"),
        TypeError("our own bug"),
    ):
        remote_unsloth._probe_cache.clear()

        async def go() -> None:
            async with httpx.AsyncClient() as http:
                try:
                    outcomes.append(
                        await remote_unsloth.remote_tools_problem(http, "http://x/v1", {})
                    )
                except TypeError:
                    outcomes.append("escaped")

        _run(go)

    assert outcomes == ["unreachable", "unreachable", "unsupported", "escaped"]


def test_deferred_learned_memory_reaches_a_relayed_peer(monkeypatch):
    from core import chat_memory

    def apply_to_request(payload, window):
        payload.messages.insert(0, ChatMessage(role = "system", content = "personal.fact_x"))

    monkeypatch.setattr(chat_memory, "apply_to_request", apply_to_request)
    remote_unsloth._probe_cache.clear()
    with _Server(handler = _remote_handler(HANDSHAKE)) as server:
        payload = ChatCompletionRequest(
            provider_type = remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE,
            provider_base_url = server.base_url,
            messages = [{"role": "user", "content": "hi"}],
            model = "m",
            stream = True,
            enable_tools = True,
            enabled_tools = ["python"],
        )

        async def go() -> None:
            response = await ri._proxy_to_external_provider(
                payload, ui_request(_CHAT_PATH, True), size_memory = True
            )
            await read_sse(response, [], [])

        _run(go)
        [chat] = [b for b in server.bodies if b["_path"].endswith("/chat/completions")]
    assert chat["_headers"]["x-unsloth-events"] == "1"
    assert chat["messages"][0]["content"] == "personal.fact_x"
