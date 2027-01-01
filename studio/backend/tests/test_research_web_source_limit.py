# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from storage import research_runs_db as research_db
from storage import studio_db

STEPS = 12
MAX_SOURCES = 40
CATALOGED_STEPS = MAX_SOURCES // 5


@pytest.fixture
def research_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.upsert_chat_thread(
        {
            "id": "thread-1",
            "title": "Research",
            "modelType": "base",
            "modelId": "local-model",
            "createdAt": 1,
        }
    )
    studio_db.upsert_chat_message(
        {
            "id": "user-1",
            "threadId": "thread-1",
            "role": "user",
            "content": [{"type": "text", "text": "how does the pump work?"}],
            "createdAt": 2,
        }
    )
    return tmp_path


def _web_results(step: int) -> str:
    return "\n\n---\n\n".join(
        f"Title: Result {step}-{rank}\nURL: https://site{step}.test/page{rank}\n"
        f"Snippet: fact-{step}-{rank}"
        for rank in range(5)
    )


def _create_run(supervisor, website_policy = None):
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "instructions": "",
            "question": "how does the pump work?",
            "websitePolicy": website_policy,
            "budgets": {
                "maxSteps": STEPS,
                "maxSources": MAX_SOURCES,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    planned = research_db.set_plan(
        "run-1",
        {
            "title": "Pump",
            "steps": [{"title": f"pump {step}", "query": f"pump {step}"} for step in range(STEPS)],
        },
    )
    research_db.approve("run-1", planned["planRevision"], planned["planHash"])


def _process(monkeypatch, supervisor, run, execute_tool):
    from core import research_runs as worker

    prompts: dict[str, list[str]] = {}

    async def fake_stream_completion(run, messages, **kwargs):
        phase = kwargs.get("phase")
        prompts.setdefault(phase, []).append(messages[1]["content"])
        if phase == "decision":
            query = f"model query {len(prompts[phase])}"
            return (
                json.dumps({"action": "search", "title": query, "query": query}),
                "",
                "stop",
                None,
            )
        if phase == "synthesis":
            return (
                "## Findings\n\nEarly claim [Result 0-0](https://site0.test/page0).",
                "",
                "stop",
                None,
            )
        return "{}", "", "stop", None

    monkeypatch.setattr(worker, "_loaded_context_length", lambda _inf = None: None)
    monkeypatch.setattr(worker, "execute_tool", execute_tool)
    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    asyncio.run(supervisor._process(run))
    assert research_db.get_run("run-1")["status"] == "completed"
    return prompts


def _supervisor():
    from core import research_runs as worker
    return worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))


def _run_searches(monkeypatch):
    supervisor = _supervisor()
    _create_run(supervisor)
    searches = []

    def fake_execute_tool(name, arguments, **kwargs):
        searches.append(arguments)
        return _web_results(len(searches) - 1)

    return _process(
        monkeypatch, supervisor, research_db.claim_next(supervisor.worker_id), fake_execute_tool
    )


def test_web_results_past_the_source_limit_stay_out_of_the_evidence(research_home, monkeypatch):
    prompts = _run_searches(monkeypatch)
    run = research_db.get_run("run-1")

    assert len(run["sources"]) == MAX_SOURCES
    late = [(step, rank) for step in range(CATALOGED_STEPS, STEPS) for rank in range(5)]
    for prompt in [*prompts["synthesis"], *prompts["synthesis_audit"], prompts["decision"][-1]]:
        assert not any(f"fact-{step}-{rank}" in prompt for step, rank in late)
        assert not any(f"https://site{step}.test/page{rank}" in prompt for step, rank in late)
    assert all(f"fact-{step}-0" in prompts["synthesis"][-1] for step in range(CATALOGED_STEPS))
    assert "[Result 0-0](https://site0.test/page0)" in run["report"]
    assert "5 results were left out because the source list is full." in prompts["decision"][-1]


def test_resumed_steps_past_the_source_limit_stay_out_of_the_evidence(research_home, monkeypatch):
    supervisor = _supervisor()
    _create_run(supervisor)
    for step in range(CATALOGED_STEPS):
        for rank in range(5):
            research_db.upsert_source(
                "run-1",
                step,
                f"https://site{step}.test/page{rank}",
                f"Result {step}-{rank}",
                f"fact-{step}-{rank}",
                None,
            )
    for step in range(CATALOGED_STEPS + 1):
        research_db.upsert_execution_step(
            "run-1",
            step,
            f"pump {step}",
            f"pump {step}",
            "completed",
            {"action": "search", "input": f"pump {step}", "excerpt": _web_results(step)},
            None,
        )
    run = research_db.claim_next(supervisor.worker_id)

    prompts = _process(monkeypatch, supervisor, run, lambda *_args, **_kwargs: _web_results(STEPS))

    late = CATALOGED_STEPS
    assert not any(f"fact-{late}-{rank}" in prompts["synthesis"][-1] for rank in range(5))
    assert not any(f"fact-{late}-{rank}" in prompts["decision"][0] for rank in range(5))
    assert f"fact-{late - 1}-0" in prompts["synthesis"][-1]


def test_results_the_website_policy_blocks_are_kept_as_before(research_home, monkeypatch):
    supervisor = _supervisor()
    _create_run(supervisor, {"blockedDomains": ["site0.test"]})
    searches = []

    def fake_execute_tool(name, arguments, **kwargs):
        searches.append(arguments)
        return _web_results(len(searches) - 1)

    prompts = _process(
        monkeypatch, supervisor, research_db.claim_next(supervisor.worker_id), fake_execute_tool
    )

    assert not any(
        "site0.test" in source["url"] for source in research_db.get_run("run-1")["sources"]
    )
    assert "fact-0-0" in prompts["decision"][1]
    assert "left out" not in prompts["decision"][1]


def test_empty_snippet_keeps_the_following_search_result(research_home, monkeypatch):
    supervisor = _supervisor()
    _create_run(supervisor)

    def search(name, arguments, **kwargs):
        return (
            _web_results(0).replace("fact-0-2", "").replace("fact-0-3", "first line\nsecond line")
        )

    prompts = _process(
        monkeypatch, supervisor, research_db.claim_next(supervisor.worker_id), search
    )
    sources = research_db.get_run("run-1")["sources"]
    assert [s["url"] for s in sources] == [f"https://site0.test/page{i}" for i in range(5)]
    assert sources[2]["snippet"] == ""
    assert sources[3]["snippet"] == "first line\nsecond line"
    assert "https://site0.test/page3" in prompts["synthesis"][-1]
    assert "source list is full" not in prompts["decision"][-1]
