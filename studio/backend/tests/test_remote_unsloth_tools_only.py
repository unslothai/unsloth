# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import routes.inference as ri
from core.inference import remote_unsloth as ru
from core.inference.llama_keepwarm import unattended_activity
from models.inference import ChatCompletionRequest
from routes import research_runs as rr
from storage import providers_db

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_external_provider_sampling_over_the_wire import _run, _Server  # noqa: E402
from test_remote_unsloth_connections import _remote_handler  # noqa: E402
from test_remote_unsloth_peer import HANDSHAKE, read_sse, ui_request  # noqa: E402

_CHAT_PATH = "/api/inference/chat/completions"
_FILE = [{"sha256": "a" * 64, "name": "data.parquet"}]
_NO_TOOLS = {"thread_id": "t", "enable_tools": False, "enabled_tools": None}
_ROW = {
    "id": "p1",
    "provider_type": ru.REMOTE_UNSLOTH_PROVIDER_TYPE,
    "base_url": "http://127.0.0.1:9/v1",
    "is_enabled": True,
    "display_name": "GPU box",
    "models": ["m"],
    "remote_tools_only": True,
}


class _RanHere(Exception):
    pass


def _saved(monkeypatch, **row):
    monkeypatch.setattr(providers_db, "get_provider", lambda _id: {**_ROW, **row})


def _payload(**fields):
    base = {"provider_id": "p1", "model": "m", "stream": True, "enable_tools": True}
    chat = {"messages": [{"role": "user", "content": "hi"}], "enabled_tools": ["python"]}
    return ChatCompletionRequest(**{**base, **chat, "permission_mode": "off", **fields})


def _send(
    monkeypatch,
    handshake = HANDSHAKE,
    statuses = (),
    retry = False,
    ui = True,
    row = {},
    **fields,
):
    """The chat body the peer got and its frames; ``statuses`` are its first handshake replies."""
    private = {name: fields.pop(name) for name in list(fields) if name.startswith("_")}
    replies, frames = list(statuses), []

    class _Peer(_remote_handler(handshake)):
        def do_GET(self) -> None:  # noqa: N802
            if replies:
                self.send_body(replies.pop(0), b"{}", "application/json")
            else:
                super().do_GET()

    async def select(*args, **kwargs):
        raise _RanHere

    monkeypatch.setattr(ri, "_select_request_tools", select)
    monkeypatch.setattr(ri, "resolve_provider_api_key_or_400", lambda *a, **k: "sk-unsloth-x")
    ru._probe_cache.clear()
    with _Server(handler = _Peer) as server:
        _saved(monkeypatch, base_url = server.base_url, **row)

        async def go() -> None:
            payload = _payload(**fields)
            for name, value in private.items():
                setattr(payload, name, value)
            request = ui_request(_CHAT_PATH, ui)
            try:
                response = await ri._proxy_to_external_provider(payload, request)
            except HTTPException:
                assert not server.bodies
                if not retry:
                    raise
                response = await ri._proxy_to_external_provider(payload, request)
            await read_sse(response, frames, [])
            await asyncio.gather(*list(ru._cancel_tasks))

        _run(go)
        [body] = [b for b in server.bodies if b["_path"].endswith("/chat/completions")]
        return body, frames


@pytest.mark.parametrize(
    ("fields", "status", "why"),
    [
        ({"permission_mode": "full"}, 400, "Full access"),
        ({"bypass_permissions": True}, 400, "Full access"),
        ({"sandbox_level": "low"}, 400, "Low sandbox"),
        ({"enabled_tools": ["generate_image"]}, 400, "Images and videos"),
        ({"mcp_enabled": True, "create_image_server": "s"}, 400, "Images and videos"),
        ({"rag_scope": {"project_id": "p"}}, 400, "sources"),
        ({"sandbox_attachments": _FILE}, 400, "attached files"),
        ({"session_id": "has-files"}, 400, "files kept on this computer"),
        ({"deep_research_armed": True}, 400, "Deep research"),
        ({"enabled_tools": ["python", "browser_navigate"]}, 400, "Browser and computer"),
        ({"enabled_tools": ["computer"]}, 400, "Browser and computer"),
        ({"thread_id": "t", "compact_context": True}, 400, "compact again"),
        ({"_scheduled_skill_names": frozenset("a")}, 400, "Scheduled tasks"),
        ({"_scheduled_mcp_server_ids": frozenset("s")}, 400, "Scheduled tasks"),
        ({"ui": False}, 400, "X-Unsloth-Events"),
        ({"row": {"shared_by_owner": True}}, 400, "owner shared"),
        ({"statuses": [404]}, 400, "Update Unsloth there"),
        ({"statuses": [403]}, 400, "Full access key"),
        ({"statuses": [530]}, 502, "could not be reached"),
        (
            {"handshake": ru.build_handshake(studio_version = "t", tools = False)},
            400,
            "--disable-tools",
        ),
        (
            {
                "permission_mode": "full",
                "encrypted_api_key": "k",
                "provider_type": _ROW["provider_type"],
                "provider_base_url": _ROW["base_url"],
            },
            400,
            "Full access",
        ),
    ],
)
def test_what_the_peer_cannot_run_is_refused_with_its_reason(monkeypatch, fields, status, why):
    monkeypatch.setattr(ri, "_sandbox_has_user_files", lambda session: session == "has-files")
    with pytest.raises(HTTPException) as refused:
        _send(monkeypatch, **fields)
    assert refused.value.status_code == status and why in refused.value.detail


def test_an_unattended_run_is_refused(monkeypatch):
    with unattended_activity(), pytest.raises(HTTPException, match = "Scheduled tasks"):
        _send(monkeypatch)


def test_a_restricting_tool_rule_keeps_tools_on_this_computer(monkeypatch):
    from state import tool_hooks

    monkeypatch.setattr(ri, "_connection_recall_opens_loop", lambda *a: True)
    stored = []
    monkeypatch.setattr(tool_hooks, "get_tool_hooks", lambda: tool_hooks.normalize_rules(stored))

    def rule(**fields):
        stored[:] = [{"tool": "terminal", **fields}]
        tool_hooks.invalidate()

    try:
        for action in ("ask", "deny"):
            rule(action = action)
            with pytest.raises(HTTPException, match = "tool rules"):
                _send(monkeypatch)
            with pytest.raises(_RanHere):
                _send(monkeypatch, row = {"remote_tools_only": False})
        for harmless in ({"action": "allow"}, {"scope": "model", "scope_value": "other"}):
            rule(**harmless)
            assert _send(monkeypatch)[0]["enable_tools"]
    finally:
        tool_hooks.invalidate()


def test_tool_chats_run_on_the_peer(monkeypatch):
    # 11 makes the fake peer send a deep_research card, which would start a run here.
    assert not _send(monkeypatch, enabled_tools = None, max_tokens = 11)[1]
    monkeypatch.setattr(ri, "_thread_has_saved_compaction", lambda thread: True)
    monkeypatch.setattr(ri, "_memory_tool_requested", lambda payload: True)
    body, frames = _send(monkeypatch, thread_id = "t")
    assert body["enable_tools"] and any(f.get("type") == "tool_end" for f in frames)


def test_a_retry_works_as_soon_as_the_peer_is_back(monkeypatch):
    assert _send(monkeypatch, statuses = [502], retry = True)[0]["enable_tools"]


def test_with_tools_off_nothing_runs_here_and_compact_still_works(monkeypatch):
    resets, fit = [], ri._fit_external_context
    monkeypatch.setattr(
        ri,
        "_fit_external_context",
        lambda *a, **k: resets.append(k["can_reset"]) or fit(*a, **k),
    )
    monkeypatch.setattr(ri, "_connection_recall_opens_loop", lambda *a: True)
    monkeypatch.setattr(ri, "_memory_tool_requested", lambda payload: True)
    compact = {"compact_context": True, "compaction_mode": "checkpoint"}
    assert not _send(monkeypatch, **_NO_TOOLS, **compact)[0].get("tools")
    assert resets == [True]


@pytest.mark.parametrize("fields", [{"permission_mode": "full"}, _NO_TOOLS])
def test_without_the_setting_tools_still_fall_back_here(monkeypatch, fields):
    monkeypatch.setattr(ri, "_connection_recall_opens_loop", lambda *a: True)
    with pytest.raises(_RanHere):
        _send(monkeypatch, row = {"remote_tools_only": False}, **fields)


@pytest.mark.parametrize("only_there", [True, False])
def test_a_refused_attachment_leaves_no_file_behind(monkeypatch, only_there):
    calls = []

    async def record(payload, *args, **kwargs):
        calls.append(payload)

    monkeypatch.setattr(ri, "_materialize_sandbox_attachments", record)
    monkeypatch.setattr(ri, "_proxy_to_external_provider", record)
    _saved(monkeypatch, remote_tools_only = only_there)
    request = ui_request(_CHAT_PATH)
    payload = _payload(sandbox_attachments = _FILE)
    _run(
        lambda: ri.produce_openai_chat_completions(
            payload, request, "unsloth", cancel_on_disconnect = True
        )
    )
    assert len(calls) == (1 if only_there else 2)


def test_deep_research_is_refused_until_it_moves_to_another_model(monkeypatch):
    _saved(monkeypatch)
    ref = {"providerId": "p1", "providerType": _ROW["provider_type"], "externalModel": "m"}
    run = {"id": "r1", "threadId": "t", "config": {"inferenceRequest": ref}}
    done = []
    monkeypatch.setattr(rr.db, "get_run", lambda _id: run)
    monkeypatch.setattr(rr, "get_chat_thread", lambda _id: {})
    for name in ("approve", "retry"):
        monkeypatch.setattr(rr.db, name, lambda *a, **k: done.append(k))
    for name in ("_sync_assistant", "_watch_if_unattended_stop"):
        monkeypatch.setattr(rr, name, lambda *a, **k: None)
    request = ui_request(_CHAT_PATH)
    request.scope["app"] = SimpleNamespace(state = SimpleNamespace())
    plan = rr.ApprovePlan(planRevision = 1, planHash = "a" * 64)
    for start in (
        lambda: rr._sanitize_inference_request(dict(ref), {}),
        lambda: rr.approve_research_plan("r1", plan, request, "unsloth"),
        lambda: rr.retry_research_run("r1", request, "unsloth"),
    ):
        with pytest.raises(HTTPException, match = "Deep research"):
            start()
    assert not done
    other = rr.RetryResearchRun(inferenceRequest = {"model": "local"})
    rr.retry_research_run("r1", request, "unsloth", other)
    assert done[0]["inference_request"]["model"] == "local"


def test_the_setting_is_saved_and_only_counts_on_a_remote_unsloth(tmp_path, monkeypatch):
    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    on = lambda id: providers_db.runs_tools_only_on_peer(providers_db.get_provider(id))  # noqa: E731
    try:
        for kind in ("unsloth_studio", "vllm"):
            providers_db.create_provider(kind, kind, "x", "http://x/v1", remote_tools_only = True)
        assert on("unsloth_studio") and not on("vllm")
        providers_db.update_provider("unsloth_studio", display_name = "y")
        assert on("unsloth_studio")
        providers_db.update_provider("unsloth_studio", remote_tools_only = False)
        assert not on("unsloth_studio")
    finally:
        providers_db.reset_schema_state_for_tests()
