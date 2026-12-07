# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A trim must not change the tools block: it sits near the top of the prompt, so the next turn re-reads it all."""

from __future__ import annotations

import asyncio
import json
import types

import pytest

import routes.inference as routes_mod
from core.rag import conversation_archive


def _payload(**overrides):
    fields = dict(
        enabled_tools = ["web_search", "python"],
        rag_scope = None,
        thread_id = "thread-1",
        session_id = None,
        messages = [{"role": "user", "content": "hi"}],
        bypass_permissions = False,
        context_overflow = "truncate_oldest",
        context_policy = None,
        deep_research_armed = None,
        memory = False,
    )
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


@pytest.fixture
def saved_thread(monkeypatch):
    archived = {"yes": False}
    monkeypatch.setattr(
        routes_mod, "_thread_has_conversation_archive", lambda _tid: archived["yes"]
    )
    monkeypatch.setattr(conversation_archive, "can_archive", lambda thread_id: bool(thread_id))
    monkeypatch.setattr(routes_mod, "_enabled_agent_skills", lambda: [])
    monkeypatch.setattr(routes_mod, "_memory_tool_requested", lambda payload: False)
    monkeypatch.delenv("UNSLOTH_CONTEXT_OVERFLOW", raising = False)
    return archived


def _select(
    payload,
    *,
    tools_on = True,
    **kwargs,
):
    return asyncio.run(
        routes_mod._select_request_tools(payload, tools_on = tools_on, mcp_allowed = False, **kwargs)
    )


def _names(tools):
    return [tool["function"]["name"] for tool in tools]


def _rendered(
    tools,
    *,
    checkpoint_fitted = False,
    payload = None,
):
    """The two prompt pieces the selection decides: the tools block and the system nudge."""
    nudge = routes_mod._apply_compaction_nudge(
        "base.", tools, checkpoint_fitted = checkpoint_fitted, payload = payload
    )
    return json.dumps(tools, sort_keys = True), nudge


@pytest.mark.parametrize("checkpoint_fitted", [False, True])
def test_the_prompt_head_is_the_same_before_and_after_the_first_archive(
    saved_thread, checkpoint_fitted
):
    payload = _payload()
    before = _select(payload, checkpoint_fitted = checkpoint_fitted)
    saved_thread["yes"] = True
    after = _select(payload, checkpoint_fitted = checkpoint_fitted)

    assert "search_conversation" in _names(before)
    assert _names(before) == _names(after)
    assert _rendered(before, checkpoint_fitted = checkpoint_fitted, payload = payload) == _rendered(
        after, checkpoint_fitted = checkpoint_fitted, payload = payload
    )


def test_the_nudge_offered_before_any_trim_does_not_claim_turns_were_removed(saved_thread):
    tools = _select(_payload())
    _, nudge = _rendered(tools)

    assert "call search_conversation before answering" in nudge
    assert "This conversation is long" not in nudge


def test_no_offer_when_nothing_can_be_archived(saved_thread, monkeypatch):
    # No truncation requested: no trim, so no archive.
    assert "search_conversation" not in _names(_select(_payload(context_overflow = None)))
    # An incognito chat is never saved, so nothing it says is ever archived.
    monkeypatch.setattr(conversation_archive, "can_archive", lambda thread_id: False)
    assert "search_conversation" not in _names(_select(_payload()))
    # No thread at all.
    assert "search_conversation" not in _names(_select(_payload(thread_id = None)))


def test_tools_off_still_waits_for_an_archive(saved_thread, monkeypatch):
    monkeypatch.setattr("core.inference.checkpoint.enabled", lambda: True)
    payload = _payload()
    assert _select(payload, tools_on = False, checkpoint_fitted = True) == []
    saved_thread["yes"] = True
    assert _names(_select(payload, tools_on = False, checkpoint_fitted = True)) == [
        "search_conversation"
    ]


def test_an_existing_archive_is_still_searchable_with_truncation_off(saved_thread):
    saved_thread["yes"] = True
    assert "search_conversation" in _names(_select(_payload(context_overflow = None)))


def test_a_search_before_the_first_trim_says_nothing_was_removed(monkeypatch):
    from core.inference import tools as tools_mod

    def no_recall(*_args, **_kwargs):
        raise AssertionError("retrieval must not run on an empty archive")

    monkeypatch.setattr(conversation_archive, "enabled", lambda: True)
    monkeypatch.setattr(conversation_archive, "has_archive", lambda thread_id: False)
    monkeypatch.setattr(conversation_archive, "recall", no_recall)
    answer = tools_mod._search_conversation({"query": "what I told you"}, {"thread_id": "t"})

    assert answer.startswith("No earlier turns of this conversation have been archived")
    assert "matched" not in answer
