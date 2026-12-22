# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A Remote Unsloth connection set to "Only run tools there" never runs one on this machine."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import routes.inference as ri
from core.inference import remote_unsloth
from core.inference.llama_keepwarm import unattended_activity
from models.inference import ChatCompletionRequest
from storage import providers_db

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_external_provider_sampling_over_the_wire import _run, _Server  # noqa: E402
from test_remote_unsloth_connections import _remote_handler  # noqa: E402
from test_remote_unsloth_peer import HANDSHAKE, read_sse, ui_request  # noqa: E402

_CHAT_PATH = "/api/inference/chat/completions"


def _row(base_url: str, **changes) -> dict:
    return {
        "id": "p1",
        "provider_type": remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE,
        "base_url": base_url,
        "is_enabled": True,
        "display_name": "GPU box",
        "models": ["m"],
        "remote_tools_only": True,
        **changes,
    }


def _send(
    monkeypatch,
    *,
    handler = None,
    base_url = None,
    row = None,
    ui_events = True,
    private = None,
    clear_probe = True,
    chats = None,
    **fields,
):
    """The chat bodies the peer got and the frames sent back; a tool picked here is a failure."""

    async def no_local_tools(payload, *args, **kwargs):
        raise AssertionError("tools were about to run on this machine")

    monkeypatch.setattr(ri, "_select_request_tools", no_local_tools)
    monkeypatch.setattr(ri, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-unsloth-x")
    if clear_probe:
        remote_unsloth._probe_cache.clear()
    frames: list[dict] = []
    chats = [] if chats is None else chats
    with _Server(handler = handler or _remote_handler(HANDSHAKE)) as server:
        saved = _row(base_url or server.base_url, **(row or {}))
        monkeypatch.setattr(ri.providers_db, "get_provider", lambda _id: saved)
        payload = ChatCompletionRequest(
            **{
                "provider_id": "p1",
                "messages": [{"role": "user", "content": "hi"}],
                "model": "m",
                "stream": True,
                "enable_tools": True,
                "enabled_tools": ["python"],
                "permission_mode": "off",
                **fields,
            }
        )
        for name, value in (private or {}).items():
            setattr(payload, name, value)

        async def go() -> None:
            response = await ri._proxy_to_external_provider(
                payload, ui_request(_CHAT_PATH, ui_events)
            )
            await read_sse(response, frames, [])
            await asyncio.gather(*list(remote_unsloth._cancel_tasks))

        try:
            _run(go)
        finally:
            chats += [b for b in server.bodies if b["_path"].endswith("/chat/completions")]
    return chats, frames


def _refusal(monkeypatch, **kwargs) -> HTTPException:
    chats: list[dict] = []
    with pytest.raises(HTTPException) as caught:
        _send(monkeypatch, chats = chats, **kwargs)
    assert not chats, "a refused message still reached the peer"
    assert caught.value.detail.startswith("This message was not sent, because GPU box is set to")
    return caught.value


def test_an_ordinary_tool_chat_runs_on_the_peer(monkeypatch):
    [body], frames = _send(monkeypatch)
    assert body["enable_tools"] is True and body["enabled_tools"] == ["python"]
    assert any(frame.get("type") == "tool_end" for frame in frames)


_ATTACHMENT = [{"sha256": "a" * 64, "name": "data.parquet"}]


@pytest.mark.parametrize(
    ("fields", "why"),
    [
        ({"permission_mode": "full"}, "Full access"),
        ({"bypass_permissions": True}, "Full access"),
        ({"sandbox_level": "low"}, "Low sandbox"),
        ({"enabled_tools": ["python", "generate_image"]}, "Images and videos"),
        ({"mcp_enabled": True, "create_image_server": "srv-1"}, "Images and videos"),
        ({"rag_scope": {"project_id": "p"}}, "sources"),
        ({"sandbox_attachments": _ATTACHMENT}, "attached files"),
        ({"deep_research_armed": True}, "Deep research"),
        ({"enabled_tools": ["python", "browser_navigate"]}, "Browser and computer use"),
        ({"enabled_tools": ["computer"]}, "Browser and computer use"),
        ({"thread_id": "t", "compact_context": True}, "compact again"),
        ({"private": {"_scheduled_skill_names": frozenset({"a"})}}, "Scheduled tasks"),
        ({"private": {"_scheduled_mcp_server_ids": frozenset({"s"})}}, "Scheduled tasks"),
        ({"ui_events": False}, "X-Unsloth-Events"),
        ({"row": {"shared_by_owner": True}}, "owner shared"),
    ],
)
def test_what_only_this_machine_can_run_is_refused_with_its_reason(monkeypatch, fields, why):
    refused = _refusal(monkeypatch, **fields)
    assert refused.status_code == 400 and why in refused.detail


def test_an_unattended_run_is_refused(monkeypatch):
    with unattended_activity():
        assert "Scheduled tasks" in _refusal(monkeypatch).detail


def test_a_chat_with_files_on_this_machine_is_refused(monkeypatch):
    monkeypatch.setattr(ri, "_sandbox_has_user_files", lambda session_id: True)
    assert "Start a new chat" in _refusal(monkeypatch, session_id = "s").detail


def test_a_long_or_remembered_chat_stays_on_the_peer(monkeypatch):
    monkeypatch.setattr(ri, "_thread_has_saved_compaction", lambda thread_id: True)
    monkeypatch.setattr(ri, "_memory_tool_requested", lambda payload: True)
    [body], _ = _send(monkeypatch, thread_id = "t")
    assert body["enable_tools"] is True


def test_saved_memory_alone_does_not_ask_the_peer_for_tools(monkeypatch):
    monkeypatch.setattr(ri, "_memory_tool_requested", lambda payload: True)
    [body], _ = _send(monkeypatch, thread_id = "t", enable_tools = False, enabled_tools = None)
    assert not body.get("enable_tools") and not body.get("tools")


@pytest.mark.parametrize("only_there", [True, False])
def test_a_long_chat_with_tools_off_is_not_searched_here(monkeypatch, only_there):
    monkeypatch.setattr(ri, "_connection_recall_opens_loop", lambda payload, ui_events: True)
    fields = {"thread_id": "t", "enable_tools": False, "enabled_tools": None}
    row = {"remote_tools_only": only_there}
    if only_there:
        [body], _ = _send(monkeypatch, row = row, **fields)
        assert not body.get("tools")
    else:
        with pytest.raises(AssertionError, match = "about to run on this machine"):
            _send(monkeypatch, row = row, **fields)


def test_a_chat_with_tools_off_can_still_be_compacted(monkeypatch):
    seen = []
    fit = ri._fit_external_context

    def record(*args, **kwargs):
        seen.append(kwargs.get("can_reset"))
        return fit(*args, **kwargs)

    monkeypatch.setattr(ri, "_fit_external_context", record)
    [body], _ = _send(
        monkeypatch,
        thread_id = "t",
        enable_tools = False,
        enabled_tools = None,
        compact_context = True,
        compaction_mode = "checkpoint",
    )
    assert seen == [True] and not body.get("tools")


def _handler(status: int, handshake = None):
    base = _remote_handler(handshake)

    class _Problem(base):
        def do_GET(self) -> None:  # noqa: N802
            if handshake is None:
                self.send_body(status, b"{}", "application/json")
            else:
                super().do_GET()

    return _Problem


@pytest.mark.parametrize(
    ("handler", "status", "why"),
    [
        (_handler(404), 400, "Update Unsloth there"),
        (_handler(403), 400, "Full access key"),
        (_handler(530), 502, "could not be reached"),
        (
            _handler(200, remote_unsloth.build_handshake(studio_version = "t", tools = False)),
            400,
            "--disable-tools",
        ),
    ],
)
def test_a_peer_that_cannot_run_tools_is_named_as_the_reason(monkeypatch, handler, status, why):
    refused = _refusal(monkeypatch, handler = handler)
    assert refused.status_code == status and why in refused.detail


def test_a_retry_works_as_soon_as_the_peer_is_back(monkeypatch):
    class _Restarting(_remote_handler(HANDSHAKE)):
        asked = 0

        def do_GET(self) -> None:  # noqa: N802
            type(self).asked += 1
            if type(self).asked == 1:
                self.send_body(502, b"", "text/plain")
            else:
                super().do_GET()

    # One server for both sends: the probe is cached by address.
    with _Server(handler = _Restarting) as server:
        assert _refusal(monkeypatch, base_url = server.base_url).status_code == 502
        _send(monkeypatch, base_url = server.base_url, clear_probe = False)
        assert any(b["_path"].endswith("/chat/completions") for b in server.bodies)


def test_a_request_with_its_own_key_is_held_to_the_setting(monkeypatch):
    refused = _refusal(
        monkeypatch,
        permission_mode = "full",
        encrypted_api_key = "k",
        provider_type = remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE,
        provider_base_url = "http://127.0.0.1:9/v1",
    )
    assert "Full access" in refused.detail


def test_an_ordinary_connection_still_falls_back_to_this_machine(monkeypatch):
    with pytest.raises(AssertionError, match = "about to run on this machine"):
        _send(monkeypatch, row = {"remote_tools_only": False}, permission_mode = "full")


def test_a_research_card_from_the_peer_is_dropped(monkeypatch):
    # The fake peer answers max_tokens 11 with a deep_research card, which would start a run here.
    _, frames = _send(monkeypatch, enabled_tools = None, max_tokens = 11)
    assert not any(frame.get("tool_name") == "deep_research" for frame in frames)


@pytest.mark.parametrize(("only_there", "copied"), [(True, False), (False, True)])
def test_a_refused_attachment_leaves_no_file_behind(monkeypatch, only_there, copied):
    """A copy would mark the chat as having files here, and refuse it from then on."""
    calls = []

    async def materialize(payload):
        calls.append(payload)

    async def proxy(*args, **kwargs):
        return "proxied"

    monkeypatch.setattr(ri, "_materialize_sandbox_attachments", materialize)
    monkeypatch.setattr(ri, "_proxy_to_external_provider", proxy)
    row = _row("http://127.0.0.1:9/v1", remote_tools_only = only_there)
    monkeypatch.setattr(ri.providers_db, "get_provider", lambda _id: row)
    payload = ChatCompletionRequest(
        provider_id = "p1",
        messages = [{"role": "user", "content": "hi"}],
        model = "m",
        stream = True,
        sandbox_attachments = _ATTACHMENT,
    )
    _run(
        lambda: ri.produce_openai_chat_completions(
            payload, ui_request(_CHAT_PATH), "unsloth", cancel_on_disconnect = True
        )
    )
    assert bool(calls) is copied


def test_deep_research_refuses_the_connection(monkeypatch):
    from routes import research_runs

    monkeypatch.setattr(research_runs.providers_db, "get_provider", lambda _id: _row("http://x/v1"))
    request = {
        "providerId": "p1",
        "providerType": remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE,
        "externalModel": "m",
    }
    with pytest.raises(HTTPException) as caught:
        research_runs._sanitize_inference_request(request, {})
    assert caught.value.status_code == 400 and "Deep research" in caught.value.detail


@pytest.mark.parametrize("action", ["approve", "retry"])
def test_an_earlier_deep_research_run_is_held_to_the_setting(monkeypatch, action):
    from routes import research_runs

    changed = []
    run = {"id": "r1", "threadId": "t", "config": {"inferenceRequest": {"providerId": "p1"}}}
    monkeypatch.setattr(research_runs.providers_db, "get_provider", lambda _id: _row("http://x/v1"))
    monkeypatch.setattr(research_runs.db, "get_run", lambda _id: run)
    monkeypatch.setattr(research_runs.db, action, lambda *a, **k: changed.append(action))
    request = ui_request(_CHAT_PATH)
    with pytest.raises(HTTPException) as caught:
        if action == "approve":
            plan = research_runs.ApprovePlan(planRevision = 1, planHash = "a" * 64)
            research_runs.approve_research_plan("r1", plan, request, "unsloth")
        else:
            research_runs.retry_research_run("r1", request, "unsloth")
    assert caught.value.status_code == 400 and "Deep research" in caught.value.detail
    assert not changed


def test_an_earlier_deep_research_run_can_move_to_another_model(monkeypatch):
    from routes import research_runs

    run = {"id": "r1", "threadId": "t", "config": {"inferenceRequest": {"providerId": "p1"}}}
    monkeypatch.setattr(research_runs.providers_db, "get_provider", lambda _id: _row("http://x/v1"))
    monkeypatch.setattr(research_runs.db, "get_run", lambda _id: run)
    monkeypatch.setattr(research_runs, "get_chat_thread", lambda _id: {})
    monkeypatch.setattr(research_runs, "_sync_assistant", lambda *a, **k: None)
    monkeypatch.setattr(research_runs, "_watch_if_unattended_stop", lambda *a, **k: None)
    retried = []
    monkeypatch.setattr(research_runs.db, "retry", lambda *a, **k: retried.append(k))
    payload = research_runs.RetryResearchRun(inferenceRequest = {"model": "local"})
    request = ui_request(_CHAT_PATH)
    request.scope["app"] = SimpleNamespace(state = SimpleNamespace())
    research_runs.retry_research_run("r1", request, "unsloth", payload)
    assert retried[0]["inference_request"]["model"] == "local"


def test_the_setting_is_saved_and_only_counts_on_a_remote_unsloth(tmp_path, monkeypatch):
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    try:
        for provider_type in (remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE, "vllm"):
            providers_db.create_provider(
                id = provider_type,
                provider_type = provider_type,
                display_name = "x",
                base_url = "http://x/v1",
                remote_tools_only = True,
            )
        remote = providers_db.get_provider(remote_unsloth.REMOTE_UNSLOTH_PROVIDER_TYPE)
        assert remote["remote_tools_only"] is True
        assert providers_db.runs_tools_only_on_peer(remote)
        assert not providers_db.runs_tools_only_on_peer(providers_db.get_provider("vllm"))
        providers_db.update_provider(remote["id"], display_name = "y")
        assert providers_db.get_provider(remote["id"])["remote_tools_only"] is True
        providers_db.update_provider(remote["id"], remote_tools_only = False)
        assert providers_db.get_provider(remote["id"])["remote_tools_only"] is False
    finally:
        providers_db.reset_schema_state_for_tests()
