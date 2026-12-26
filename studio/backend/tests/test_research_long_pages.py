# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import pytest

from core import research_runs as worker
from core.inference import tools
from storage import research_runs_db as research_db
from storage import studio_db


LINKED = "https://example.org/long-page"
QUESTION = f"Summarize {LINKED}"
SEARCH = "Title: Similar\nURL: https://other.test/tools\nSnippet: A list of similar tools."
BODY = "".join(f"Paragraph {i:04}. The survey covers {i:04}.\n" for i in range(1000))
CITED = f"[{LINKED}]({LINKED})"
FINISH = {"action": "finish", "title": "done"}


def _fetch(**extra):
    return {"action": "fetch", "title": "Read on", "url": LINKED, **extra}


@pytest.fixture
def research_home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.setattr(tools, "_loaded_context_tokens", lambda: None)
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
            "content": [{"type": "text", "text": QUESTION}],
            "createdAt": 2,
        }
    )
    return tmp_path


def _create(
    rag_scope = None,
    queries = ("similar tools",),
    **budgets,
):
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model"},
            "ragScope": rag_scope,
            "instructions": "",
            "question": QUESTION,
            "budgets": {
                "maxSteps": 8,
                "maxSources": 40,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
                **budgets,
            },
        },
    )
    planned = research_db.set_plan(
        "run-1",
        {"title": "Plan", "steps": [{"title": query, "query": query} for query in queries]},
    )
    research_db.approve("run-1", planned["planRevision"], planned["planHash"])


def _process(
    monkeypatch,
    decisions,
    pages = (("text", LINKED, BODY),),
    documents = "",
    context_length = None,
):
    calls: list[dict] = []
    prompts: dict[str, list[tuple[str, str]]] = {}
    replies = iter(decisions)
    downloads = [] if callable(pages) else list(pages)
    execute_tool = tools.execute_tool

    def fake_tool(name, arguments, **kwargs):
        if name == "search_knowledge_base":
            return documents
        calls.append(arguments)
        return execute_tool(name, arguments, **kwargs) if "url" in arguments else SEARCH

    def download(*args, **kwargs):
        if callable(pages):
            return pages(*args, **kwargs)
        return downloads.pop(0) if len(downloads) > 1 else downloads[0]

    async def fake_stream_completion(run, messages, **kwargs):
        phase = kwargs.get("phase")
        prompts.setdefault(phase, []).append((messages[0]["content"], messages[1]["content"]))
        if phase == "decision":
            reply = next(replies, FINISH)
            return reply if isinstance(reply, str) else json.dumps(reply), "", "stop", None
        if phase == "synthesis":
            return f"## Findings\n\nMany sites are covered [survey]({LINKED}).", "", "stop", None
        return "not json", "", "stop", None

    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    monkeypatch.setattr(tools, "_download_page", download)
    monkeypatch.setattr(worker, "execute_tool", fake_tool)
    monkeypatch.setattr(worker, "_loaded_context_length", lambda *_a: context_length)
    monkeypatch.setattr(supervisor, "_stream_completion", fake_stream_completion)
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    return research_db.get_run("run-1"), calls, prompts


def _parts(prompt):
    return re.findall(
        r"\[Characters (\d+) to (\d+) of (\d+) on this page\]\n(.*?)(?=\n\n### |\n</untrusted)",
        prompt,
        re.DOTALL,
    )


def test_a_long_linked_page_is_not_passed_off_as_complete(research_home, monkeypatch):
    _create()
    finished, _, prompts = _process(monkeypatch, [FINISH])

    assert finished["status"] == "completed"
    for phase in ("decision", "synthesis_audit", "synthesis"):
        [(start, end, total, text)] = _parts(prompts[phase][0][1])
        assert (start, end, total) == ("0", "12000", str(len(BODY)))
        assert BODY[:12000].startswith(text) and len(text) > 11_990
        assert "web_search" not in prompts[phase][0][1]
    assert finished["report"].endswith(f"*Read only in part, because of length: {CITED}*")
    assert finished["steps"][0]["result"]["excerpt"].startswith("[Characters 0 to 12000 of")


def test_the_model_can_read_a_long_page_to_its_end(research_home, monkeypatch):
    _create(maxSources = 1)
    starts = [12000, 24000, 36000]
    finished, calls, prompts = _process(monkeypatch, [_fetch(start = s) for s in starts])

    assert calls == [{"url": LINKED}, *({"url": LINKED, "start": s} for s in starts)]
    assert [source["url"] for source in finished["sources"]] == [LINKED]
    excerpts = [step["result"]["excerpt"].split("\n", 1)[1] for step in finished["steps"]]
    assert "".join(excerpts) == BODY
    for index, reached in enumerate(["12000", "24000", "36000"]):
        system, prompt = prompts["decision"][index]
        assert (
            f'read up to character {reached} of {len(BODY)}, read on with "start":{reached}'
            in prompt
        )
        assert '"start" value' in system
    system, prompt = prompts["decision"][-1]
    assert "read up to" not in prompt and '"start" value' not in system
    assert len(_parts(prompts["synthesis"][0][1])) == 4
    assert "Read only in part" not in finished["report"]


def test_asking_for_a_part_already_read_reads_on(research_home, monkeypatch):
    _create()
    _, calls, _ = _process(
        monkeypatch, [_fetch(start = 12000), _fetch(start = 12000), _fetch(), _fetch()]
    )

    assert calls == [
        {"url": LINKED},
        {"url": LINKED, "start": 12000},
        {"url": LINKED, "start": 24000},
        {"url": LINKED, "start": 36000},
        {"query": "similar tools"},
    ]


@pytest.mark.parametrize("page", ["Short.", BODY], ids = ["read in full", "read in part"])
def test_a_page_already_read_can_still_be_searched_for(research_home, monkeypatch, page):
    _create(maxSteps = 2)
    search = {"action": "search", "title": "Who links to it", "query": LINKED}
    _, calls, _ = _process(monkeypatch, [search], pages = [("text", LINKED, page)])

    assert calls == [{"url": LINKED}, {"query": LINKED}]


def test_a_round_start_reads_on_from_a_cut_between_lines(research_home, monkeypatch):
    page = "".join(f"Paragraph {i:04}. The survey covers site {i:04}.\n" for i in range(1000))
    _create()
    finished, calls, _ = _process(
        monkeypatch, [_fetch(start = 12000)] * 3, pages = [("text", LINKED, page)]
    )

    assert [call.get("start", 0) for call in calls if "url" in call] == [0, 11970, 23940, 35910]
    excerpts = [step["result"]["excerpt"].split("\n", 1)[1] for step in finished["steps"][:4]]
    assert "".join(excerpts) == page


@pytest.mark.parametrize(
    "start", ["12000", 12000.0, 999_999, float("inf"), -5, "next", [12000], None]
)
def test_an_odd_start_still_reads_on(research_home, monkeypatch, start):
    _create()
    finished, calls, _ = _process(monkeypatch, [_fetch(start = start)])

    assert finished["status"] == "completed"
    assert calls[1] == {"url": LINKED, "start": 12000}


def test_a_page_not_read_yet_is_read_from_its_beginning(research_home, monkeypatch):
    _create()
    other = {"action": "fetch", "title": "Open", "url": "https://other.test/tools", "start": 12000}
    search = {"action": "search", "title": "Find", "query": "similar tools"}
    _, calls, _ = _process(monkeypatch, [search, other])

    assert calls[2] == {"url": "https://other.test/tools"}


@pytest.mark.parametrize("prefix", ["Error: ", "Exit code 1\n"])
def test_page_text_that_starts_like_an_error_is_read(research_home, monkeypatch, prefix):
    page = BODY[:12000] + prefix + BODY[12000:]
    _create()
    finished, calls, _ = _process(
        monkeypatch, [_fetch(start = 12000), _fetch()], pages = [("text", LINKED, page)]
    )

    assert [step["status"] for step in finished["steps"][:3]] == ["completed"] * 3
    assert [call.get("start", 0) for call in calls][:2] == [0, 12000] and calls[2]["start"] > 23000
    assert prefix in finished["steps"][1]["result"]["excerpt"]


def test_a_fetch_that_fails_is_still_a_failed_step(research_home, monkeypatch):
    _create(maxSteps = 2)
    pages = [("text", LINKED, BODY), "Failed to fetch URL: timed out"]
    finished, _, _ = _process(monkeypatch, [_fetch(start = 12000)], pages = pages)

    assert [step["status"] for step in finished["steps"]] == ["completed", "failed"]


def test_a_page_that_got_shorter_is_a_failed_step(research_home, monkeypatch):
    _create(maxSteps = 2)
    pages = [("text", LINKED, BODY), ("text", LINKED, "short")]
    finished, _, _ = _process(monkeypatch, [_fetch(start = 12000)], pages = pages)

    assert finished["status"] == "completed"
    assert [step["status"] for step in finished["steps"]] == ["completed", "failed"]


@pytest.mark.parametrize("count", [190, 1600])
def test_reading_on_skips_nothing_on_a_page_full_of_links(research_home, monkeypatch, count):
    words = [f"entry{i:04}" for i in range(count)]
    links = "".join(f'<p><a href="/wiki/{word}/{"x" * 40}">{word}</a></p>' for word in words)
    _create()
    finished, _, _ = _process(
        monkeypatch,
        [_fetch(start = 12000)],
        pages = [("html", LINKED, f"<html><body><main>{links}</main></body></html>")],
    )

    text = "".join(
        re.sub(r"\A\[Characters .*\]\n", "", step["result"]["excerpt"])
        for step in finished["steps"]
        if step["result"]["action"] == "fetch"
    )
    assert re.findall(r"entry\d{4}", text) == words


def test_reading_on_joins_parts_that_end_between_lines(research_home, monkeypatch):
    page = "".join(f"Line {i:04} of the uneven page now.\n" for i in range(1000))
    _create()
    finished, calls, _ = _process(
        monkeypatch, [_fetch(start = 12000), _fetch()], pages = [("text", LINKED, page)]
    )

    parts = [step["result"]["excerpt"].split("\n", 1)[1] for step in finished["steps"]]
    assert "".join(parts) == page
    assert calls[1]["start"] == len(parts[0]) < 12000 and parts[0].endswith("\n")


def test_a_page_that_fits_adds_nothing_to_the_prompts(research_home, monkeypatch):
    _create()
    page = BODY[:11_000]
    finished, _, prompts = _process(monkeypatch, [FINISH], pages = [("text", LINKED, page)])

    for phase in ("decision", "synthesis_audit", "synthesis"):
        system, prompt = prompts[phase][0]
        assert page in prompt
        assert "[Characters" not in prompt and "read up to" not in prompt
        assert '"start"' not in system
    assert "Read only in part" not in finished["report"]
    assert not {"start", "readTo", "pageChars"} & finished["steps"][0]["result"].keys()


def test_the_note_survives_a_small_prompt_budget(research_home, monkeypatch):
    _create()
    _, _, prompts = _process(monkeypatch, [FINISH], context_length = 6144)

    decision, report = prompts["decision"][0][1], prompts["synthesis"][0][1]
    match = re.search(r'read up to character (\d+) of \d+, read on with "start":\1 ', decision)
    assert match
    assert "[Earlier evidence truncated]" in decision
    assert f"[Characters 0 to {match.group(1)} of {len(BODY)} on this page]" in report
    assert "[Evidence truncated]" in report


def _resume():
    conn = research_db.get_connection()
    try:
        conn.execute(
            "UPDATE research_runs SET status = 'running', lease_owner = NULL, lease_expires_at = 0"
        )
        conn.commit()
    finally:
        conn.close()


def test_a_resumed_run_reads_on_from_where_it_stopped(research_home, monkeypatch):
    _create()
    _process(monkeypatch, [_fetch(start = 12000)])
    _resume()
    finished, calls, prompts = _process(monkeypatch, [_fetch(start = 24000)])

    assert finished["status"] == "completed"
    assert 'read on with "start":24000' in prompts["decision"][0][1]
    assert calls == [{"url": LINKED, "start": 24000}]
    assert [int(part[0]) for part in _parts(prompts["synthesis"][0][1])] == [0, 12000, 24000]


def test_a_run_saved_before_page_parts_still_resumes(research_home, monkeypatch):
    _create()
    _process(monkeypatch, [FINISH])
    result = {"action": "fetch", "input": LINKED, "sourceCount": 1, "excerpt": BODY[:12000]}
    research_db.upsert_execution_step("run-1", 0, "Read", LINKED, "completed", result)
    _resume()
    finished, calls, prompts = _process(monkeypatch, [_fetch(start = 12000)])

    assert finished["status"] == "completed"
    assert calls == [{"query": "similar tools"}]
    assert "Paragraph 0010." in prompts["synthesis"][0][1]


def test_cut_document_passages_say_so(research_home, monkeypatch):
    sources = [
        {
            "chunkId": f"c{i}",
            "documentId": "d",
            "filename": "a.pdf",
            "page": i,
            "text": "word " * 600,
        }
        for i in range(4)
    ]
    documents = "text" + tools.RAG_SOURCES_SENTINEL + json.dumps(sources)
    _create(rag_scope = {"kb_id": "kb"}, maxSteps = 2)
    _, _, prompts = _process(
        monkeypatch,
        [{"action": "search", "title": "Find", "query": "similar tools"}],
        pages = [("text", LINKED, "short page")],
        documents = documents,
    )

    documents = prompts["synthesis"][0][1].split("Knowledge base:\n", 1)[1]
    assert documents.split("\n</untrusted", 1)[0].endswith("[Evidence truncated]")
    assert len(documents.split("\n</untrusted", 1)[0]) == 6000


def test_cut_app_results_say_so():
    source = {"kind": "mcp", "filename": "Notes · search", "snippet": "fact " * 700}

    assert worker._mcp_evidence([source, source]).count("[Evidence truncated]") == 2
    assert "[Evidence truncated]" not in worker._mcp_evidence([source])


def test_reading_ahead_leaves_no_gap(research_home, monkeypatch):
    _create()
    skips = [_fetch(start = 24000), _fetch(start = 36000), _fetch(start = 36000)]
    finished, calls, _ = _process(monkeypatch, skips)

    assert [call.get("start", 0) for call in calls] == [0, 12000, 24000, 36000]
    assert "Read only in part" not in finished["report"]


def test_a_resumed_run_still_reads_on_a_scraped_page(research_home, monkeypatch):
    from core.rag import web_rank

    monkeypatch.setattr(
        web_rank, "retrieve_web_chunks", lambda *_a, **_k: ("<chunk>survey</chunk>", [])
    )
    other = "https://other.test/tools"
    _create(maxAutoScrape = 1)
    search = {"action": "search", "title": "Find", "query": "similar tools"}
    first, _, _ = _process(monkeypatch, [search])
    _resume()
    read_on = {"action": "fetch", "title": "Read on", "url": other, "start": 16000}
    finished, calls, prompts = _process(monkeypatch, [read_on])

    assert f"({other})" in first["report"].rsplit("Read only in part", 1)[1]
    assert 'read on with "start":16000' in prompts["decision"][0][1]
    assert calls == [{"url": other, "start": 16000}]
    assert f"({other})" in finished["report"].rsplit("Read only in part", 1)[1]


def test_a_long_scraped_page_can_be_read_on(research_home, monkeypatch):
    from core.rag import web_rank

    seen = []

    def retrieve(pages, *_a, **_k):
        seen.extend(page["text"] for page in pages)
        return "<chunk>survey</chunk>", []

    monkeypatch.setattr(web_rank, "retrieve_web_chunks", retrieve)
    other = "https://other.test/tools"
    _create(maxAutoScrape = 1)
    search = {"action": "search", "title": "Find", "query": "similar tools"}
    read_on = {"action": "fetch", "title": "Read on", "url": other, "start": 16000}
    _, calls, prompts = _process(monkeypatch, [search, read_on])

    assert all("web_search" not in text for text in seen)
    assert f"[Characters 0 to 16000 of {len(BODY)} on {other}]" in prompts["synthesis"][0][1]
    assert calls[-1] == {"url": other, "start": 16000}


@pytest.mark.parametrize(
    "unreadable",
    [
        ("text", "https://other.test/tools", ""),
        "(PDF contains no extractable text; scanned image-only document)",
    ],
)
def test_an_unreadable_auto_scrape_does_not_prevent_a_later_fetch(
    research_home, monkeypatch, unreadable
):
    from core.rag import web_rank

    other = "https://other.test/tools"
    good = "https://good.test/tools"
    monkeypatch.setitem(
        globals(),
        "SEARCH",
        SEARCH + f"\n\n---\n\nTitle: Useful\nURL: {good}\nSnippet: More useful tools.",
    )
    ranked = []
    other_reads = 0

    def download(url, **_kwargs):
        nonlocal other_reads
        if url == other:
            other_reads += 1
            if other_reads == 1:
                return unreadable
            return ("text", other, "The second fetch recovered the evidence.")
        if url == good:
            return ("text", good, "Valid evidence from another page.")
        return ("text", LINKED, "The linked page.")

    def retrieve(pages, *_args, **_kwargs):
        ranked.extend(pages)
        # Even if only the good page ranks, the other URL must not count as read.
        return "<chunk>Valid evidence from another page.</chunk>", []

    monkeypatch.setattr(web_rank, "retrieve_web_chunks", retrieve)
    _create(maxAutoScrape = 2)
    search = {"action": "search", "title": "Find", "query": "similar tools"}
    finished, calls, prompts = _process(monkeypatch, [search, _fetch(url = other)], pages = download)

    assert finished["status"] == "completed"
    assert [call["url"] for call in calls if call.get("url") == other] == [other, other]
    assert [page["url"] for page in ranked] == [good]
    assert "The second fetch recovered the evidence." in prompts["synthesis"][0][1]
    assert "Valid evidence from another page." in prompts["synthesis"][0][1]


def test_a_model_repeating_one_fetch_still_runs_the_planned_searches(research_home, monkeypatch):
    planned = ["first topic", "second topic", "third topic"]
    _create(queries = planned, maxSteps = 6)
    finished, calls, _ = _process(monkeypatch, [_fetch()] * 6)

    assert finished["status"] == "completed"
    assert [call["query"] for call in calls if "query" in call] == planned
    assert [call.get("start", 0) for call in calls if "url" in call] == [0, 12000, 24000]


@pytest.mark.parametrize("resumed", [False, True])
def test_a_long_page_does_not_crowd_other_pages_out_of_the_report(
    research_home, monkeypatch, resumed
):
    other = "https://other.test/tools"
    short = BODY[:9000] + "The answer is on the shorter page."
    pages = [("text", LINKED, BODY), ("text", other, short), ("text", LINKED, BODY)]
    search = {"action": "search", "title": "Find", "query": "similar tools"}
    decisions = [search, _fetch(url = other), *(_fetch(start = s) for s in (12000, 24000, 36000))]
    _create()
    _, _, prompts = _process(monkeypatch, decisions, pages = pages)
    if resumed:
        _resume()
        _, _, prompts = _process(monkeypatch, [FINISH])

    for phase in ("synthesis_audit", "synthesis"):
        prompt = prompts[phase][0][1]
        assert "The answer is on the shorter page." in prompt
        assert len(_parts(prompt)) == 4


@pytest.mark.parametrize(
    "cut, closing",
    [
        ("Text.\n\n```python\nx = 1", "```"),
        ("~~~~\n```\nx = 1", "~~~~"),
        ("- ```python\n  x = 1", "  ```"),
        ("> ```python\n> x = 1", "> ```"),
        ("```python\nx = 1\n```", None),
        ("Uses ``` in a sentence.", None),
    ],
)
def test_the_note_stays_out_of_a_code_block_the_report_was_cut_in(cut, closing):
    source = {"url": LINKED, "title": LINKED}
    noted = worker._with_partly_read_note(cut, [source], {LINKED: (1, 2)})

    body = f"{cut}\n{closing}" if closing else cut
    assert noted == f"{body}\n\n*Read only in part, because of length: {CITED}*"
