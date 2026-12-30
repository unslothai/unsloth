# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from core.inference.tools import RAG_SOURCES_SENTINEL
from storage import research_runs_db as research_db
from storage import studio_db

STEPS = 12
REPORT = "## Findings\n\nThe manual covers it [Document: manual.pdf, p. 1]."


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
        f"Title: Result {step}-{rank}\nURL: https://example.test/{step}/{rank}\n"
        f"Snippet: web-{step}-{rank} " + "w" * 400
        for rank in range(5)
    )


def _passage(index: int) -> str:
    return "d" * 800 + f" manual-fact-{index} " + "d" * 1_200


def _knowledge_base_results(step: int) -> str:
    sources = [
        {
            "chunkId": f"chunk-{index}",
            "documentId": "doc-1",
            "filename": "manual.pdf",
            "page": index + 1,
            "text": _passage(index),
        }
        for index in range(step, step + 5)
    ]
    text = "\n\n".join(source["text"] for source in sources)
    return text + RAG_SOURCES_SENTINEL + json.dumps(sources)


def _synthesis_prompt(
    monkeypatch,
    knowledge_base,
    context_length = None,
    query = "pump",
    max_sources = 100,
) -> str:
    from core import research_runs as worker

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "ragScope": {"thread_id": "thread-1"},
            "instructions": "",
            "question": "how does the pump work?",
            "budgets": {
                "maxSteps": STEPS,
                "maxSources": max_sources,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    planned = research_db.set_plan(
        "run-1",
        {
            "title": "Pump",
            "steps": [
                {"title": f"{query} {step}", "query": f"{query} {step}"} for step in range(STEPS)
            ],
        },
    )
    research_db.approve("run-1", planned["planRevision"], planned["planHash"])
    searches = {"web_search": 0, "search_knowledge_base": 0}

    def fake_execute_tool(name, arguments, **kwargs):
        step = searches[name]
        searches[name] += 1
        return _web_results(step) if name == "web_search" else knowledge_base(step)

    prompts = []

    async def fake_stream_completion(run, messages, **kwargs):
        if kwargs.get("phase") == "synthesis":
            prompts.append(messages[1]["content"])
            return REPORT, "", "stop", None
        return "not json", "", "stop", None

    monkeypatch.setattr(worker, "_loaded_context_length", lambda _inf = None: context_length)
    monkeypatch.setattr(worker, "execute_tool", fake_execute_tool)
    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    assert research_db.get_run("run-1")["status"] == "completed"
    return prompts[-1]


def test_every_step_keeps_its_top_document_passage_in_the_report_prompt(research_home, monkeypatch):
    prompt = _synthesis_prompt(monkeypatch, _knowledge_base_results)

    assert all(f"manual-fact-{step}" in prompt for step in range(STEPS))
    assert all(f"web-{step}-0" in prompt for step in range(STEPS))


def test_web_results_do_not_use_up_the_room_for_document_passages(research_home, monkeypatch):
    prompt = _synthesis_prompt(monkeypatch, _knowledge_base_results, max_sources = 40)

    assert all(f"manual-fact-{step}" in prompt for step in range(STEPS))
    assert all(f"Document: manual.pdf, page {step + 1}\n" in prompt for step in range(STEPS))
    assert len(research_db.get_run("run-1")["sources"]) == 40


def test_small_context_keeps_passages_when_both_catalogs_fill(research_home, monkeypatch):
    def distinct_chunks(step):
        sources = [
            {
                "chunkId": f"{index:08d}-1111-4222-8333-444455556666",
                "documentId": "9b2f6c1e-7d4a-4f0b-9c3e-2a1b5d6e7f80",
                "filename": "manual.pdf",
                "page": index + 1,
                "text": _passage(index),
            }
            for index in range(step * 5, step * 5 + 5)
        ]
        return (
            "\n\n".join(source["text"] for source in sources)
            + RAG_SOURCES_SENTINEL
            + json.dumps(sources)
        )

    prompt = _synthesis_prompt(monkeypatch, distinct_chunks, context_length = 8_192, max_sources = 40)

    assert all(f"web-{step}-0" in prompt for step in range(8))
    assert not any(f"web-{step}-0" in prompt for step in range(8, STEPS))
    assert "https://example.test/0/0" in prompt
    assert "Document: manual.pdf, page 1\ndddd" in prompt


def test_web_results_keep_their_room_when_the_documents_match_nothing(research_home, monkeypatch):
    prompt = _synthesis_prompt(
        monkeypatch, lambda _step: "No matching chunks were found in the knowledge base."
    )

    assert all(f"web-{step}-{rank}" in prompt for step in range(STEPS) for rank in range(5))


def test_small_context_keeps_web_results_when_the_documents_match_nothing(
    research_home, monkeypatch
):
    prompt = _synthesis_prompt(
        monkeypatch,
        lambda _step: "No matching chunks were found in the knowledge base.",
        context_length = 8_192,
        query = "centrifugal pump cooling data sheet maintenance interval seal replacement guide",
    )

    assert all(f"web-{step}-0" in prompt for step in range(STEPS))


def test_web_only_catalog_is_not_trimmed(research_home, monkeypatch):
    prompt = _synthesis_prompt(
        monkeypatch,
        lambda _step: "No matching chunks were found in the knowledge base.",
        context_length = 4_096,
    )

    catalog = prompt.split("<source_catalog>\n", 1)[1].split("</source_catalog>", 1)[0]
    assert catalog.count("URL: ") == len(research_db.get_run("run-1")["sources"])


def _search_notes(
    count,
    web,
    hits = 5,
    size = 2_300,
):
    from core import research_runs as worker

    notes = []
    for step in range(count):
        ids = [f"own-{step}", *(f"shared-{index}" for index in range(1, hits))]
        sources = [
            {
                "kind": "knowledge_base",
                "chunkId": chunk,
                "documentId": "d",
                "filename": "handbook.pdf",
                "page": 1,
                "snippet": f"<{chunk}>" + "p" * (size - 2 * len(chunk) - 5) + f"</{chunk}>",
            }
            for chunk in ids
        ]
        text = worker._truncate_evidence(worker._passages_text(sources), 6_000)
        part = worker._with_sources(f"Knowledge base:\n{text}", sources)
        notes.append((f"### Step {step}\nInput: q", "Result:\n" + "Z" * web, part))
    return notes


@pytest.mark.parametrize("limit", [1_500, 6_000, 20_000, 32_000, 200_000])
@pytest.mark.parametrize("web", [400, 12_000])
@pytest.mark.parametrize("count", [1, 2, 5, 10])
def test_passages_take_no_room_from_the_web_and_stay_under_the_ceiling(count, web, limit):
    from core import research_runs as worker

    notes = _search_notes(count, web)
    cut_per_search = [tuple("".join(part) for part in note) for note in notes]
    before = worker._bounded_synthesis_evidence(cut_per_search, limit)
    after = worker._fit_attachments(notes, 0, limit)

    assert after.count("Z") == before.count("Z")
    assert len(after) <= min(limit, len(before) + worker._MORE_PASSAGES_CHARS)
    if limit == 200_000:
        chunks = [f"own-{step}" for step in range(count)] + [f"shared-{n}" for n in range(1, 5)]
        assert all(after.count(f"</{chunk}>") == 1 for chunk in chunks)
        assert after.index(f"<own-{count - 1}>") < after.index("<shared-1>")


ENGLISH = "Employees may take up to 16 weeks of paid parental leave, in 1 or 2 blocks. "
CHINESE = "在本公司工作满12个月的员工，最多可以享受16周的带薪育儿假，可以分两次休完。"
TABLE = "| 2024-03 | 1,204.50 | 38.2% | 17,433 | 0.914 |\n"


def _notes_in(sentence, web, count):
    from core import research_runs as worker

    size = 2_000 if sentence is ENGLISH else 850
    notes = []
    for step in range(count):
        sources = [
            {
                "chunkId": f"{step}-{hit}",
                "filename": "handbook.pdf",
                "page": hit,
                "snippet": (sentence * 99)[:size],
            }
            for hit in range(10)
        ]
        text = worker._truncate_evidence(worker._passages_text(sources), 6_000)
        part = worker._with_sources(f"Knowledge base:\n{text}", sources)
        notes.append((f"### Step {step}\nInput: q", "Result:\n" + (ENGLISH * 200)[:web], part))
    return notes


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("slack", [1_000, 6_000, 20_000])
@pytest.mark.parametrize("sentence", [ENGLISH, CHINESE, TABLE])
def test_more_passages_stay_in_the_room_of_a_long_context(sentence, slack, count):
    from core import research_runs as worker

    notes = _notes_in(sentence, 12_000, count)
    before = worker._bounded_synthesis_evidence(notes, 10**6)
    room = worker._prompt_cost(before) + slack
    after = worker._fit_attachments(notes, room, 15_000)

    assert len(after) > len(before)
    assert worker._prompt_cost(after) <= room


@pytest.mark.parametrize(
    "sentence, web, count, more",
    [
        (ENGLISH, 500, 1, 10_000),
        (ENGLISH, 500, 2, 9_000),
        (ENGLISH, 12_000, 1, 4_000),
        (CHINESE, 500, 1, 2_000),
        (CHINESE, 500, 2, 0),
        (CHINESE, 12_000, 1, 0),
        (TABLE, 500, 2, 0),
    ],
)
def test_more_passages_leave_a_small_context_room_for_the_answer(
    monkeypatch, sentence, web, count, more
):
    from core import research_runs as worker

    monkeypatch.setattr(worker, "_loaded_context_length", lambda _inference = None: 16_384)
    notes, beside = _notes_in(sentence, web, count), 14_000
    before = worker._bounded_synthesis_evidence(notes, 22_864)
    after, _ = worker._fit_synthesis_context(notes, [], beside)

    most = max(worker._prompt_cost(before), (16_384 - 2_048) * 3 - beside)
    assert worker._prompt_cost(after) <= most
    assert len(after) - len(before) >= more


def test_app_results_stay_beside_the_passages():
    from core import research_runs as worker

    notes = _search_notes(1, 400)
    app = {"kind": "mcp", "filename": "Notes - search", "snippet": "app result"}
    sources = [*notes[0][-1].sources, app]
    part = worker._with_sources(f"{notes[0][-1]}{worker._mcp_evidence([app])}", sources)
    evidence = worker._fit_attachments([(*notes[0][:-1], part)], 0, 100_000)

    assert "app result" in evidence.split("### Passages found")[0]
    assert "</shared-4>" in evidence.split("### Passages found")[1]


def test_same_words_and_chunk_number_in_different_documents_keep_both_identities():
    from core.research_runs import _best_passages

    hits = [
        {"chunkId": "1", "documentId": name, "filename": name, "snippet": "Same terms"}
        for name in ("lease", "annex")
    ]
    fitted = _best_passages([hits, hits], 500)
    assert fitted.complete == {("lease", "1"), ("annex", "1")}
    assert fitted.count("Same terms") == 2
    assert not _best_passages([hits], 45).complete


def test_overlapping_passages_of_a_page_are_sent_once_and_both_count_as_read():
    from core.research_runs import _best_passages

    page = "".join(f"w{n:03} " for n in range(200))
    hits = [
        {
            "chunkId": str(start),
            "documentId": "d",
            "filename": "a.pdf",
            "page": 1,
            "sourcePage": 0,
            "start": start,
            "end": start + 500,
            "snippet": page[start : start + 500],
        }
        for start in (0, 400)
    ]
    fitted = _best_passages([hits], 5_000)
    assert all(fitted.count(word) == 1 for word in page[:900].split())
    assert fitted.complete == {("d", "0"), ("d", "400")}

    moved = [hits[0], {**hits[1], "snippet": "z" * 500}]
    assert "z" * 500 in _best_passages([moved], 5_000)
