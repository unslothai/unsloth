# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import csv
from types import SimpleNamespace

import pytest

from storage import research_runs_db as research_db
from storage import studio_db


FIRST_DRAFT = "## Findings\n\n" + ("The evidence says a great deal. " * 120).strip()
SHORTER_DRAFT = "## Findings\n\nToo little."
# A run that gathers no source fails before synthesis.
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
        return "not json", "", "stop", {"prompt_tokens": 70, "completion_tokens": 7}

    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    asyncio.run(supervisor._research(claimed))
    finished = research_db.get_run("run-1")
    finished["phases"] = phases
    return finished


@pytest.mark.parametrize(
    ("recovery_finish", "recovery_usage", "expected"),
    [
        ("length", {"prompt_tokens": 8, "completion_tokens": 2}, ["998", "5", "1003"]),
        ("stop", {"prompt_tokens": 8, "completion_tokens": 2}, ["8", "2", "10"]),
        ("stop", None, None),
    ],
)
def test_account_counts_only_the_delivered_report(
    research_home, monkeypatch, recovery_finish, recovery_usage, expected
):
    from storage.profile_stats_db import compute_profile_stats, export_usage_csv

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"prompt_tokens": 998, "completion_tokens": 5}),
        recovery = (SHORTER_DRAFT, "", recovery_finish, recovery_usage),
    )
    message_id = finished["assistantMessageId"]
    message = studio_db.get_chat_message("thread-1", message_id)
    assert "contextUsage" not in message["metadata"]
    if expected is None:
        assert "researchUsage" not in message["metadata"]
        assert len(export_usage_csv().splitlines()) == 1
        return

    def check_usage():
        stats = compute_profile_stats(days = 1)
        assert stats["totals"]["chatTokens"] == stats["daily"][0]["tokens"] == int(expected[2])
        assert stats["totals"]["apiTokens"] == 0
        _, row = csv.reader(export_usage_csv().splitlines())
        assert row[2:] == ["chat", "local-model", *expected, "0"]

    check_usage()
    studio_db.fork_chat_thread(
        "thread-1", message_id, "copy", message["createdAt"] + 1, iter(["u", "a"]).__next__
    )
    # A fork drops researchRunId, so synthesis counts must stay out of context calibration.
    copy = studio_db.get_chat_message("copy", "a")
    assert "contextUsage" not in copy["metadata"]
    assert copy["metadata"]["researchUsage"] == message["metadata"]["researchUsage"]
    check_usage()
    studio_db.delete_chat_threads(["copy", "thread-1"])
    check_usage()


@pytest.mark.parametrize(
    ("synthesis_text", "recovery_text", "recovery_finish", "counted"),
    [
        (FIRST_DRAFT, SHORTER_DRAFT, "length", [10]),
        (FIRST_DRAFT, SHORTER_DRAFT, "stop", [1003]),
        ("", "", "stop", [1003, 10]),
    ],
    ids = ["first draft kept", "recovery kept", "neither usable"],
)
def test_a_report_call_that_was_not_delivered_is_still_counted(
    research_home, monkeypatch, synthesis_text, recovery_text, recovery_finish, counted
):
    from storage import api_usage_db

    receipts = []
    monkeypatch.setattr(api_usage_db, "enqueue_api_usage", receipts.append)
    first = {"prompt_tokens": 998, "completion_tokens": 5, "cached_tokens": 600}
    try:
        _run_synthesis(
            monkeypatch,
            synthesis = (synthesis_text, "", "length", first),
            recovery = (
                recovery_text,
                "",
                recovery_finish,
                {"prompt_tokens": 8, "completion_tokens": 2},
            ),
        )
    except ValueError:
        assert not synthesis_text
    assert sorted(r.total_tokens for r in receipts) == sorted(counted)
    assert {(r.model, r.origin) for r in receipts} == {("local-model", "app")}
    assert [r.cached_tokens for r in receipts if r.total_tokens == 1003] == [600] * (
        1003 in counted
    )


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
    """external_provider maps refusals and Gemini SAFETY/RECITATION stops to content_filter."""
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
    """_validate_report_sources deletes a model-authored source list after the draft is chosen."""
    padding = "## Sources\n\n" + "".join(f"- [ref {n}](https://e.test/{n})\n" for n in range(200))

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (FIRST_DRAFT, "", "length", {"completion_tokens": 16384}),
        recovery = (SHORTER_DRAFT + "\n\n" + padding, "", "length", {"completion_tokens": 16384}),
    )

    assert len(SHORTER_DRAFT + "\n\n" + padding) > len(FIRST_DRAFT)
    assert finished["status"] == "completed"
    assert FIRST_DRAFT in finished["report"]


OVERVIEW = "## Overview\n\nDemand rose 4% in 2025."
RECOMMENDATIONS = "## Recommendations\n\nAdd four hours of overnight battery storage by 2030."
ENERGY_SOURCES = (
    "## Sources\n\nSolar and wind now supply 38% of generation; gas covers the evening peak."
)
BIBLIOGRAPHY = (
    "## References\n\n- [Grid report](https://example.test/grid)\n"
    "- https://example.test/what-happened"
)
QUOTED_BIBLIOGRAPHY = "**Source List**\n\n> [Grid report](https://example.test/grid)"
GROUPED_BIBLIOGRAPHY = (
    "## Works Cited\n\n"
    "### Grid operator\n\n1. [Grid report](https://example.test/grid)\n\n"
    "### Regulator\n\n1. [Winter outlook](https://example.test/winter)"
)
CONCLUSION_WITH_SOURCE_LEAD_IN = (
    "## Conclusion\n\nSources:\n\n"
    "- Solar and wind cover daytime demand.\n- Gas covers the evening peak."
)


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
        (
            f"{OVERVIEW}\n\n**Bibliography**\n\n1. Smith, J. (2024). Grid reliability. Energy Journal.",
            OVERVIEW,
        ),
        (
            f"{OVERVIEW}\n\n{CONCLUSION_WITH_SOURCE_LEAD_IN}",
            f"{OVERVIEW}\n\n{CONCLUSION_WITH_SOURCE_LEAD_IN}",
        ),
        (
            f"{OVERVIEW}\n\n{GROUPED_BIBLIOGRAPHY}\n\n{RECOMMENDATIONS}",
            f"{OVERVIEW}\n\n{RECOMMENDATIONS}",
        ),
        (
            f"{OVERVIEW}\n\n## Sources\n\n{RECOMMENDATIONS}",
            f"{OVERVIEW}\n\n## Sources\n\n{RECOMMENDATIONS}",
        ),
        (f"{QUOTED_BIBLIOGRAPHY}\n\n{BIBLIOGRAPHY}\n\n{RECOMMENDATIONS}", RECOMMENDATIONS),
    ],
    ids = [
        "substantive-sources",
        "middle-bibliography",
        "terminal-bibliography",
        "terminal-plain-text-bibliography",
        "terminal-colon-lead-in",
        "grouped-middle-bibliography",
        "empty-middle-section",
        "consecutive-bibliographies-at-start",
    ],
)
def test_source_sections_in_the_saved_report(research_home, monkeypatch, draft, expected):
    finished = _run_synthesis(
        monkeypatch,
        synthesis = (draft, "", "stop", None),
        recovery = ("", "", "stop", None),
    )

    assert finished["status"] == "completed"
    assert finished["report"] == expected


@pytest.mark.parametrize(
    "section, claims",
    [
        (
            "## Sources\n\n### Generation mix",
            "- Solar and wind supply 38% of annual generation.\n- Gas covers the evening peak.",
        ),
        ("**Sources**", "- Rooftop solar supplied most of the added daytime capacity."),
    ],
    ids = ["nested-atx", "bold"],
)
def test_keeps_substantive_source_sections_with_cited_bullets(
    research_home, monkeypatch, section, claims
):
    report = (
        f"{OVERVIEW}\n\n{section}\n\n{claims}\n"
        "- [Grid operator](https://example.test/what-happened)\n\n"
        f"{RECOMMENDATIONS}"
    )

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (report, "", "stop", None),
        recovery = ("", "", "stop", None),
    )

    assert finished["report"] == report.replace("[Grid operator]", "[What happened]")


def test_retained_sections_still_validate_their_links(research_home, monkeypatch):
    code = "```markdown\n## Sources\n- https://literal.example.test/file\n```"
    opening = f"{OVERVIEW}\n\n{code}"
    references = "  ## References ##\n\n- [Grid report](https://example.test/what-happened)"
    closing = (
        "**Recommendations**\n\n"
        "Confirm with [the operator](https://example.test/what-happened) "
        "before using [the draft schedule](https://invented.test/schedule)."
    )
    report = f"{opening}\n\n{references}\n\n{closing}\n\n{BIBLIOGRAPHY}".replace("\n", "\r\n")

    finished = _run_synthesis(
        monkeypatch,
        synthesis = (report, "", "stop", None),
        recovery = ("", "", "stop", None),
    )

    expected = (
        f"{opening}\n\n**Recommendations**\n\n"
        "Confirm with [What happened](https://example.test/what-happened) "
        "before using the draft schedule."
    )
    assert finished["report"] == expected.replace("\n", "\r\n")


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
    """Anything put under a cut-off report can land inside an unterminated container."""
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
    """The validators strip citations the catalogs do not back."""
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
    """Connection refusals are unknowable at budget time, so the last attempt uses the old default budget."""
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
    """The recovery prompt is longer, so a shared prompt+output window can refuse it at the same budget."""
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
