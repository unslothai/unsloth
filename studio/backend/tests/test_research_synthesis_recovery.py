# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The synthesis recovery pass must not destroy the report it exists to rescue."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from storage import research_runs_db as research_db
from storage import studio_db


FIRST_DRAFT = "## Findings\n\n" + ("The evidence says a great deal. " * 120).strip()
SHORTER_DRAFT = "## Findings\n\nToo little."
# One gathered source: a run that gathers nothing fails before synthesis.
SEARCH_RESULT = (
    "Title: What happened\nURL: https://example.test/what-happened\n"
    "Snippet: It happened on a Tuesday."
)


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
            "content": [{"type": "text", "text": "what happened?"}],
            "createdAt": 2,
        }
    )
    from core import research_runs as worker

    monkeypatch.setattr(worker, "execute_tool", lambda *args, **kwargs: SEARCH_RESULT)
    return tmp_path


def _claimed_run(supervisor, external: bool = False) -> dict:
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": (
                {
                    "model": "local-model",
                    "providerType": "gemini",
                    "providerId": "p1",
                    "externalModel": "gemini-3.6-flash",
                    "maxOutputTokens": 32_768,
                }
                if external
                else {"model": "local-model"}
            ),
            "ragScope": None,
            "instructions": "",
            "question": "what happened?",
            "budgets": {
                "maxSteps": 1,
                "maxSources": 5,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    planned = research_db.set_plan(
        "run-1", {"title": "Plan", "steps": [{"title": "Look it up", "query": "what happened"}]}
    )
    research_db.approve("run-1", planned["planRevision"], planned["planHash"])
    return research_db.claim_next(supervisor.worker_id)


def _run_synthesis(monkeypatch, *, synthesis, recovery) -> dict:
    from core import research_runs as worker

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    claimed = _claimed_run(supervisor)
    phases: list[str] = []

    async def fake_stream_completion(run, messages, **kwargs):
        phase = kwargs.get("phase")
        phases.append(phase)
        if phase == "synthesis":
            return synthesis
        if phase == "synthesis_recovery":
            return recovery
        return "not json", "", "stop", None

    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    asyncio.run(supervisor._research(claimed))
    finished = research_db.get_run("run-1")
    finished["phases"] = phases
    return finished


def test_an_empty_recovery_does_not_discard_the_report_it_was_rescuing(research_home, monkeypatch):
    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = ("", "", "stop", None),
    )

    assert "synthesis_recovery" in finished["phases"]
    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]


def test_two_length_stops_deliver_the_longer_draft_with_a_notice(research_home, monkeypatch):
    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (SHORTER_DRAFT, "", "length", {"completion_tokens": 16384}),
    )

    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]
    assert "Incomplete report." in finished["report"]


def test_a_longer_recovery_still_wins(research_home, monkeypatch):
    recovered = FIRST_DRAFT + "\n\nAnd the conclusion."

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (SHORTER_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (recovered, "", "stop", None),
    )

    assert finished["status"] == "completed"
    assert finished["report"].strip() == recovered
    assert "Incomplete report." not in finished["report"]


def test_a_complete_report_never_runs_the_recovery_pass(research_home, monkeypatch):
    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "stop", None),
        recovery = ("", "", "stop", None),
    )

    assert "synthesis_recovery" not in finished["phases"]
    assert finished["status"] == "completed"
    assert finished["report"].strip() == FIRST_DRAFT.strip()


def test_two_empty_attempts_still_fail_the_run(research_home, monkeypatch):
    with pytest.raises(ValueError, match = "no safely identifiable final report"):
        _run_synthesis(
            monkeypatch,
            synthesis = ("", "", "stop", None),
            recovery = ("", "", "stop", None),
        )


def test_attempts_emptied_by_validation_still_fail_the_run(research_home, monkeypatch):
    only_sources = "## Sources\n\n- [invented](https://invented.test/report)"

    with pytest.raises(ValueError, match = "no safely identifiable final report"):
        _run_synthesis(
            monkeypatch,
            synthesis = (only_sources, "", "length", {"completion_tokens": 16384}),
            recovery = (only_sources, "", "length", {"completion_tokens": 16384}),
        )


def test_a_complete_recovery_beats_a_longer_truncated_first_draft(research_home, monkeypatch):
    """A length finish is unfinished text, so a complete recovery beats a longer truncated draft."""
    complete = "## Findings\n\nDemand outran supply.\n\n## Conclusion\n\nDone."

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (complete, "", "stop", None),
    )

    assert finished["status"] == "completed"
    assert finished["report"].strip() == complete
    assert "Incomplete report." not in finished["report"]


@pytest.mark.parametrize("finish_reason", [None, "future_reason"])
def test_only_an_explicit_stop_lets_a_shorter_recovery_outrank_the_draft(
    research_home, monkeypatch, finish_reason
):
    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (SHORTER_DRAFT, "", finish_reason, None),
    )

    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]
    assert SHORTER_DRAFT not in finished["report"]
    assert "Incomplete report." in finished["report"]


def test_a_filtered_recovery_does_not_outrank_a_longer_draft(research_home, monkeypatch):
    """`content_filter` is external_provider's mapping for a refusal and for Gemini's
    SAFETY/RECITATION stops, so that text is a fragment, not a finished report."""
    refusal = "I can't help with that."

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (refusal, "", "content_filter", None),
    )

    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]
    assert refusal not in finished["report"]


def test_a_recovery_padded_with_a_source_list_does_not_win_on_length(research_home, monkeypatch):
    """_validate_report_sources deletes a model-authored source list after the draft is
    chosen, so counting it would trade a real report for one that reduces to nothing."""
    padding = "## Sources\n\n" + "".join(f"- [ref {n}](https://e.test/{n})\n" for n in range(200))

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (SHORTER_DRAFT + "\n\n" + padding, "", "length", {"completion_tokens": 16384}),
    )

    # The padded recovery would win a raw-length tiebreak, which is the whole point.
    assert len(SHORTER_DRAFT + "\n\n" + padding) > len(FIRST_DRAFT)
    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]


OVERVIEW = "## Overview\n\nDemand rose 4% in 2025."
RECOMMENDATIONS = "## Recommendations\n\nAdd four hours of overnight battery storage by 2030."
ENERGY_SOURCES = (
    "## Sources\n\nSolar and wind now supply 38% of generation; gas covers the evening peak."
)
BIBLIOGRAPHY = "## References\n\n- [Grid report](https://example.test/grid)\n- https://example.test/what-happened"


@pytest.mark.parametrize(
    "draft, expected",
    [
        (
            f"{OVERVIEW}\n\n{ENERGY_SOURCES}\n\n{RECOMMENDATIONS}",
            f"{OVERVIEW}\n\n{ENERGY_SOURCES}\n\n{RECOMMENDATIONS}",
        ),
        (
            f"{OVERVIEW}\n\n{BIBLIOGRAPHY}\n\n{RECOMMENDATIONS}",
            f"{OVERVIEW}\n\n{RECOMMENDATIONS}",
        ),
        (f"{OVERVIEW}\n\n{RECOMMENDATIONS}\n\n{BIBLIOGRAPHY}", f"{OVERVIEW}\n\n{RECOMMENDATIONS}"),
    ],
    ids = ["substantive-sources", "middle-bibliography", "terminal-bibliography"],
)
def test_only_a_source_list_is_removed_from_the_saved_report(
    research_home, monkeypatch, draft, expected
):
    finished = _run_synthesis(
        monkeypatch,
        synthesis = (draft, "", "stop", None),
        recovery = ("", "", "stop", None),
    )

    assert finished["status"] == "completed"
    assert finished["report"] == expected


@pytest.mark.parametrize(
    "tail",
    [
        "```python\nctx = 32768,\nrope_scaling =",
        "  ```python\n  ctx = 32768,",
        "> ```python\n> ctx = 32768,",
        "- step one\n\n  ```python\n  ctx = 32768,",
        "```python `example`\n\nand then",
        "| model | ctx |\n|---|---|\n| gemma |",
        "Demand outran supply because the",
    ],
    ids = [
        "fence",
        "indented-fence",
        "quoted-fence",
        "listed-fence",
        "info-backticks",
        "table",
        "prose",
    ],
)
def test_the_notice_leads_the_report_whatever_the_truncation_left_open(
    research_home, monkeypatch, tail
):
    """A report that ran out of budget stops wherever it happened to be, so anything put
    UNDER it can land inside an unterminated container. The first line is inside nothing."""
    finished = _run_synthesis(
        monkeypatch,
        synthesis = (f"## Findings\n\n{tail}", "", "length", {"completion_tokens": 16384}),
        recovery = ("", "", "stop", None),
    )

    report = finished["report"]
    assert report.startswith("> **Incomplete report.**")
    assert tail.strip().splitlines()[-1] in report


def test_a_recovery_padded_with_invented_citations_does_not_win_on_length(
    research_home, monkeypatch
):
    """The validators strip citations the catalogs do not back, so counting them would
    trade a substantive draft for one that shrinks the moment it is validated."""
    invented = "\n\n".join(f"See [ref {n}](https://invented-{n}.test/page)" for n in range(90))

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (SHORTER_DRAFT + "\n\n" + invented, "", "length", {"completion_tokens": 16384}),
    )

    assert len(SHORTER_DRAFT + "\n\n" + invented) > len(FIRST_DRAFT)
    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]


def test_a_refused_report_budget_falls_back_rather_than_losing_the_run(research_home, monkeypatch):
    """None of the ways a connection can refuse are knowable when the budget is resolved, so
    the last attempt is made at the budget every run had before the ceiling was read."""
    from core import research_runs as worker

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    monkeypatch.setattr(
        worker.providers_db, "get_provider", lambda _id: {"max_output_tokens": 32_768}
    )
    claimed = _claimed_run(supervisor, external = True)
    asked: list[int | None] = []

    async def refuse_the_raised_budget(run, messages, **kwargs):
        if kwargs.get("phase") != "synthesis":
            return "not json", "", "stop", None
        budget = kwargs.get("max_tokens")
        asked.append(budget)
        if budget and budget > worker._SYNTHESIS_MAX_TOKENS:
            raise ValueError("max_tokens is too large for this model")
        return FIRST_DRAFT, "", "stop", None

    monkeypatch.setattr(supervisor, "_stream_completion", refuse_the_raised_budget)
    asyncio.run(supervisor._research(claimed))

    assert asked == [32_768, worker._SYNTHESIS_MAX_TOKENS]
    finished = research_db.get_run("run-1")
    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]


def test_a_cancelled_run_is_not_retried_at_the_old_budget(research_home, monkeypatch):
    """The fallback covers a refused budget, not a run the user stopped."""
    from core import research_runs as worker

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    monkeypatch.setattr(
        worker.providers_db, "get_provider", lambda _id: {"max_output_tokens": 32_768}
    )
    claimed = _claimed_run(supervisor, external = True)
    calls = {"n": 0}

    async def cancel_during_synthesis(run, messages, **kwargs):
        if kwargs.get("phase") != "synthesis":
            return "not json", "", "stop", None
        calls["n"] += 1
        raise worker.RunCancelled()

    monkeypatch.setattr(supervisor, "_stream_completion", cancel_during_synthesis)
    with pytest.raises(worker.RunCancelled):
        asyncio.run(supervisor._research(claimed))

    assert calls["n"] == 1


def test_a_failed_recovery_keeps_the_draft_it_was_called_to_rescue(research_home, monkeypatch):
    """Its prompt carries instructions the first did not, so an endpoint counting prompt plus
    output against one window can refuse it at a budget the first request fit inside."""
    from core import research_runs as worker

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    monkeypatch.setattr(
        worker.providers_db, "get_provider", lambda _id: {"max_output_tokens": 32_768}
    )
    claimed = _claimed_run(supervisor, external = True)
    phases: list[str] = []

    async def refuse_only_the_recovery(run, messages, **kwargs):
        phase = kwargs.get("phase")
        phases.append(phase)
        if phase == "synthesis":
            return FIRST_DRAFT, "", "length", {"completion_tokens": 32_768}
        if phase == "synthesis_recovery":
            raise ValueError("max_tokens plus prompt exceeds the model's context window")
        return "not json", "", "stop", None

    monkeypatch.setattr(supervisor, "_stream_completion", refuse_only_the_recovery)
    asyncio.run(supervisor._research(claimed))

    assert "synthesis_recovery" in phases
    finished = research_db.get_run("run-1")
    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]
    assert "Incomplete report." in finished["report"]


def test_a_cancel_during_recovery_still_stops_the_run(research_home, monkeypatch):
    """The rescue covers a refused request, not a run the user stopped."""
    from core import research_runs as worker

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    monkeypatch.setattr(
        worker.providers_db, "get_provider", lambda _id: {"max_output_tokens": 32_768}
    )
    claimed = _claimed_run(supervisor, external = True)

    async def cancel_during_recovery(run, messages, **kwargs):
        phase = kwargs.get("phase")
        if phase == "synthesis":
            return FIRST_DRAFT, "", "length", {"completion_tokens": 32_768}
        if phase == "synthesis_recovery":
            raise worker.RunCancelled()
        return "not json", "", "stop", None

    monkeypatch.setattr(supervisor, "_stream_completion", cancel_during_recovery)
    with pytest.raises(worker.RunCancelled):
        asyncio.run(supervisor._research(claimed))
