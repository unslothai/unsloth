# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from core import research_runs
from storage import research_runs_db as research_db
from storage import studio_db

OLD_ANSWER = (
    "The ACME-500 controller supports Modbus and CAN, has a 24V input, "
    "and is mounted on DIN rail. "
) * 38
TURNS = [
    ("u1", "user", "Tell me about the ACME-500 controller's interfaces and power."),
    ("a1", "assistant", OLD_ANSWER),
    ("u2", "user", "What about its mounting and certifications?"),
    ("a2", "assistant", OLD_ANSWER),
    ("u3", "user", "And the firmware update procedure?"),
    ("a3", "assistant", OLD_ANSWER),
    ("u4", "user", "Actually we switched to the GREEN-CEDAR-12 controller instead."),
    ("a4", "assistant", "Understood, the GREEN-CEDAR-12 is now the device under discussion."),
    ("q", "user", "Research the current device's compatibility with the replacement kit."),
]
SEARCH_RESULT = (
    "Title: Kit notes\nURL: https://example.test/kit\n"
    "Snippet: The replacement kit fits several controllers. " + "Detail. " * 300
)
CONTEXT = re.compile(
    r"(?:latest request\):\n|Conversation context JSON:\n|<conversation_context_json>\n)"
    r"(.*?)(?:\n\nLatest research request:|\n\nQuestion:|\n</conversation_context_json>)",
    re.S,
)


@pytest.fixture
def research_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_thread(
        {"id": "t", "title": "Research", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    parent = None
    for index, (message_id, role, text) in enumerate(TURNS):
        studio_db.upsert_chat_message(
            {
                "id": message_id,
                "threadId": "t",
                "role": role,
                "parentId": parent,
                "content": [{"type": "text", "text": text}],
                "createdAt": 10 + index,
            }
        )
        parent = message_id
    research_db.create_run(
        run_id = "r",
        thread_id = "t",
        user_message_id = "q",
        assistant_message_id = None,
        owner_subject = "s",
        config = {
            "inferenceRequest": {"model": "m"},
            "budgets": {
                "maxSteps": 1,
                "maxSources": 5,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    return tmp_path


def _phase_contexts(monkeypatch, context_length: int) -> dict[str, str]:
    supervisor = research_runs.ResearchSupervisor(
        SimpleNamespace(state = SimpleNamespace(server_port = 1))
    )
    prompts: dict[str, str] = {}

    async def model(run, messages, **kwargs):
        prompts.setdefault(kwargs["phase"], messages[-1]["content"])
        if kwargs["phase"] == "planning":
            plan = {"title": "Kit", "steps": [{"title": "Kit", "query": "replacement kit"}]}
            return json.dumps(plan), "", "stop", None
        if kwargs["phase"] == "synthesis":
            return "## Report\n\nThe kit fits [1].", "", "stop", None
        return "{}", "", "stop", None

    async def no_refresh(_run):
        return None

    monkeypatch.setattr(supervisor, "_stream_completion", model)
    monkeypatch.setattr(research_runs, "_refresh_served_context_length", no_refresh)
    monkeypatch.setattr(research_runs, "_loaded_context_length", lambda *_: context_length)
    monkeypatch.setattr(research_runs, "execute_tool", lambda *_, **__: SEARCH_RESULT)

    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    planned = research_db.get_run("r")
    research_db.approve("r", planned["planRevision"], planned["planHash"])
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    return {phase: CONTEXT.search(prompt).group(1) for phase, prompt in prompts.items()}


@pytest.mark.parametrize(
    "context_length, phases_with_room",
    [
        (8_192, {"planning", "synthesis_audit", "synthesis"}),
        (16_384, {"planning", "decision", "synthesis_audit", "synthesis"}),
    ],
)
def test_every_phase_keeps_the_newest_chat_turns(
    research_home, monkeypatch, context_length, phases_with_room
):
    _question, full_context, _user_text = research_runs._research_question_context("t", "q")
    full_turns = json.loads(full_context)

    contexts = _phase_contexts(monkeypatch, context_length)

    assert set(contexts) == {"planning", "decision", "synthesis_audit", "synthesis"}
    for phase, context in contexts.items():
        if phase not in phases_with_room:
            assert not context or json.loads(context) is not None, phase
            continue
        turns = json.loads(context)
        assert len(turns) >= 2, phase
        assert turns[-2:] == [
            {"role": "user", "content": TURNS[6][2]},
            {"role": "assistant", "content": TURNS[7][2]},
        ], phase
        kept = full_turns[len(full_turns) - len(turns) :]
        assert turns[1:] == kept[1:], phase
        assert kept[0]["content"].startswith(turns[0]["content"]), phase


@pytest.mark.parametrize("limit", [64, 200, 512, 1_000])
def test_trim_fills_the_budget_with_escape_heavy_newest_turn(limit):
    reply = '"\\\n' * 1_000 + "x" * 188
    context = json.dumps(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": reply}],
        ensure_ascii = False,
    )

    fitted = research_runs._fit_conversation_context(context, limit)

    turns = json.loads(fitted)
    assert len(fitted) <= limit
    assert len(turns) == 1 and turns[0]["role"] == "assistant"
    kept = turns[0]["content"]
    assert reply.startswith(kept)
    longer = [{"role": "assistant", "content": reply[: len(kept) + 1]}]
    assert len(json.dumps(longer, ensure_ascii = False)) > limit


def test_trim_with_no_room_for_a_turn_keeps_an_empty_list():
    context = json.dumps([{"role": "assistant", "content": "x" * 100}])
    assert research_runs._fit_conversation_context(context, 20) == "[]"
