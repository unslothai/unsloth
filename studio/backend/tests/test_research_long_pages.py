# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import re
from itertools import count
from types import SimpleNamespace

import httpx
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
    provider = None,
    question = QUESTION,
    instructions = "",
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
            "inferenceRequest": {"model": "local-model", **(provider or {})},
            "ragScope": rag_scope,
            "instructions": instructions,
            "question": question,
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
    respond = None,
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
        if respond and (reply := respond(phase, messages[1]["content"])):
            return reply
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


@pytest.mark.parametrize("resumed", [False, True])
@pytest.mark.parametrize("scope", [{"kb_id": "kb"}, {"project_id": "project-1"}])
def test_found_passages_reach_the_report_to_their_end(research_home, monkeypatch, scope, resumed):
    sources = [
        {
            "chunkId": f"c{i}",
            "documentId": "d",
            "filename": "handbook.pdf",
            "page": i,
            "text": "Filler sentence. " * 130 + f"Fact {i} stands last.",
        }
        for i in range(5)
    ]
    documents = "text" + tools.RAG_SOURCES_SENTINEL + json.dumps(sources)
    _create(rag_scope = scope, maxSteps = 2)
    search = {"action": "search", "title": "Find", "query": "similar tools"}
    _, _, prompts = _process(monkeypatch, [search], documents = documents)
    if resumed:
        _resume()
        _, _, prompts = _process(monkeypatch, [FINISH], documents = documents)

    for phase in ("synthesis_audit", "synthesis"):
        prompt = prompts[phase][0][1]
        assert [i for i in range(5) if f"Fact {i} stands last." not in prompt] == []


ENGLISH = "Check every number against the official sources and name the page. "
CHINESE = "请以严谨的分析师身份回答，优先使用官方来源，并注明每个结论所在的页码。"
TABLE = "| 2024-03 | 1,204.50 | 38.2% | 17,433 | 0.914 |\n"


@pytest.mark.parametrize(
    "context_length, instructions, passage, searches, kept",
    [
        (16_384, CHINESE, ENGLISH * 30, 2, 19_500),
        (16_384, ENGLISH, ENGLISH * 30, 2, 21_500),
        (32_768, CHINESE, TABLE * 19, 3, 26_500),
        (32_768, ENGLISH, TABLE * 19, 3, 27_700),
    ],
)
def test_more_passages_leave_room_beside_long_instructions(
    research_home, monkeypatch, context_length, instructions, passage, searches, kept
):
    queries = [f"rule {n}" for n in range(searches)]
    _create({"kb_id": "kb"}, queries, instructions = (instructions * 250)[:8_000], maxSteps = 4)
    split, found = worker._split_rag_result, count()

    def hits(_result):
        search = next(found)
        chunks = [
            {"chunkId": f"{search}-{n}", "documentId": "d", "filename": "a.pdf", "page": n}
            for n in range(10)
        ]
        sources = [{**chunk, "text": f"{chunk['chunkId']} {passage}"} for chunk in chunks]
        return split("text" + tools.RAG_SOURCES_SENTINEL + json.dumps(sources))

    monkeypatch.setattr(worker, "_split_rag_result", hits)
    steps = [{"action": "search", "title": query, "query": query} for query in queries]
    page = [("text", LINKED, "Short.")]
    finished, _, prompts = _process(
        monkeypatch, steps, page, documents = "found", context_length = context_length
    )

    assert finished["status"] == "completed"
    prompt = "".join(prompts["synthesis"][0])
    evidence = prompt.split("<untrusted_evidence>\n")[1].split("\n</untrusted_evidence>")[0]
    beside = worker._prompt_cost(prompt.replace(evidence, "")) * 2 // 3
    assert worker._prompt_cost(evidence) + beside <= 3 * (context_length - 2_048) + 500
    assert len(evidence.split("### Passages found")[1]) >= kept


@pytest.mark.parametrize("context_length", [None, 16_384, 65_536])
@pytest.mark.parametrize("refused", ["synthesis_audit", "synthesis"])
@pytest.mark.parametrize(
    "error", [RuntimeError("context exceeded"), worker.ModelFirstOutputTimeout("too slow")]
)
def test_a_refused_request_is_asked_again_without_the_added_passages(
    research_home, monkeypatch, context_length, refused, error
):
    sources = [
        {
            "chunkId": f"c{n}",
            "documentId": "d",
            "filename": "a.pdf",
            "page": n,
            "text": f"Passage {n}. " + "word " * 780,
        }
        for n in range(5)
    ]

    def respond(phase, prompt):
        if phase == refused and len(_evidence(prompt)) > 7_000:
            raise error

    _create({"kb_id": "kb"}, maxSteps = 2)
    finished, _, prompts = _process(
        monkeypatch,
        [{"action": "search", "title": "Find", "query": "similar tools"}],
        [("text", LINKED, "Short.")],
        "text" + tools.RAG_SOURCES_SENTINEL + json.dumps(sources),
        context_length,
        respond,
    )

    assert finished["status"] == "completed"
    first, again = (_evidence(prompt) for _, prompt in prompts[refused])
    assert len(first) > 10_000 > 7_000 >= len(again) > 5_000
    assert "Passage 0." in again


def test_cut_document_passages_say_so(research_home, monkeypatch):
    sources = [
        {
            "chunkId": f"c{i}",
            "documentId": "d",
            "filename": "a.pdf",
            "page": i,
            "text": "word " * 1_200,
        }
        for i in range(6)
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
    documents = documents.split("\n</untrusted", 1)[0]
    assert documents.endswith("[Evidence truncated]")
    assert 16_000 < len(documents) <= 6_000 + worker._MORE_PASSAGES_CHARS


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


READ_TO_THE_END = [_fetch(start = start) for start in (12000, 24000, 36000)]
REPORTS = ("synthesis", "synthesis_recovery")
LEASE = "承租人应当提前三十天书面通知出租人。\n"


def _evidence(prompt):
    return prompt.split("<untrusted_evidence>\n")[1].split("\n</untrusted_evidence>")[0]


def _paragraphs(text):
    return re.findall(r"Paragraph (\d{4})\.", text)


@pytest.mark.parametrize("context_length", [65_536, 131_072])
@pytest.mark.parametrize("resumed", [False, True])
def test_a_page_read_to_its_end_reaches_the_report_whole(
    research_home, monkeypatch, context_length, resumed
):
    _create()
    _, _, prompts = _process(monkeypatch, READ_TO_THE_END, context_length = context_length)
    if resumed:
        _resume()
        _, _, prompts = _process(monkeypatch, [FINISH], context_length = context_length)

    assert _paragraphs(_evidence(prompts["synthesis"][0][1])) == _paragraphs(BODY)
    assert len(_evidence(prompts["synthesis_audit"][0][1])) <= worker._MAX_SYNTHESIS_EVIDENCE_CHARS


SERVER = {"providerType": "llama_cpp", "providerId": "c1", "externalModel": "m"}


@pytest.mark.parametrize("context_length", [None, 8_192, 16_384, 24_576, 32_768])
@pytest.mark.parametrize("provider", [None, SERVER, {**SERVER, "maxOutputTokensPublished": 2_048}])
def test_windows_up_to_32768_keep_the_old_limit(
    research_home, monkeypatch, context_length, provider
):
    _create(provider = provider)
    page = "The survey covers every single place in the whole country " * 1_000
    _, _, prompts = _process(
        monkeypatch,
        READ_TO_THE_END,
        pages = [("text", LINKED, page)],
        context_length = context_length,
    )

    for phase in ("synthesis_audit", "synthesis"):
        assert len(_evidence(prompts[phase][0][1])) <= worker._MAX_SYNTHESIS_EVIDENCE_CHARS


def _dense_audit(phase, _prompt):
    if phase == "synthesis_audit":
        return json.dumps({"outline": [LEASE * 20] * 16}), "", "stop", None


def _seed_dense_chat():
    answer = {"id": "a0", "threadId": "thread-1", "role": "assistant", "createdAt": 1}
    user = studio_db.get_chat_message("thread-1", "user-1")
    for index in range(3):
        text = [{"type": "text", "text": (LEASE * 300)[:3_900]}]
        parent = f"a{index - 1}" if index else None
        studio_db.upsert_chat_message(
            {**answer, "id": f"a{index}", "parentId": parent, "content": text}
        )
    studio_db.upsert_chat_message({**user, "parentId": "a2"})


def _seed_dense_file():
    user = studio_db.get_chat_message("thread-1", "user-1")
    file = {"id": "f", "name": "lease.txt", "content": [{"type": "text", "text": LEASE * 600}]}
    studio_db.upsert_chat_message({**user, "attachments": [file]})


@pytest.mark.parametrize("context_length", [65_536, 131_072])
@pytest.mark.parametrize("line", [LEASE, "2024-05-17,8431.20,77\n"])
@pytest.mark.parametrize("beside", ["nothing", "chat", "file", "check", "question"])
def test_dense_pages_leave_room_for_a_full_report(
    research_home, monkeypatch, context_length, line, beside
):
    {"chat": _seed_dense_chat, "file": _seed_dense_file}.get(beside, lambda: None)()
    question = f"{QUESTION} {LEASE * 400}" if beside == "question" else QUESTION
    _create(question = question, maxSteps = 12)
    _, _, prompts = _process(
        monkeypatch,
        [_fetch(start = start) for start in range(12_000, 132_000, 12_000)],
        pages = [("text", LINKED, line * 12_000)],
        context_length = context_length,
        respond = _dense_audit if beside == "check" else None,
    )

    prompt = "".join(prompts["synthesis"][0])
    letters = sum(char.isascii() and (char.isalpha() or char == " ") for char in prompt)
    tokens = letters / 3 + len(prompt) - letters
    assert tokens + worker._SYNTHESIS_MAX_TOKENS <= context_length + 500
    if context_length > 65_536:
        assert len(_evidence(prompts["synthesis"][0][1])) > worker._MAX_SYNTHESIS_EVIDENCE_CHARS


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("context exceeded"),
        worker.ModelFirstOutputTimeout("too slow"),
        worker.ModelWallClockTimeout("over the time limit"),
    ],
)
def test_a_refused_long_report_is_asked_for_again_with_the_old_limit(
    research_home, monkeypatch, error
):
    def respond(phase, prompt):
        if phase == "synthesis" and len(prompt) > 40_000:
            raise error

    _create()
    finished, _, prompts = _process(
        monkeypatch, READ_TO_THE_END, context_length = 65_536, respond = respond
    )

    assert finished["status"] == "completed"
    whole, again = (_evidence(prompt) for _, prompt in prompts["synthesis"])
    assert _paragraphs(whole) == _paragraphs(BODY)
    assert len(again) <= worker._MAX_SYNTHESIS_EVIDENCE_CHARS


@pytest.mark.parametrize("decisions, asked", [(READ_TO_THE_END, 2), ([FINISH], 1)])
def test_a_model_that_refuses_everything_is_not_asked_for_ever(
    research_home, monkeypatch, decisions, asked
):
    reports = []

    def respond(phase, _prompt):
        if phase in REPORTS:
            reports.append(phase)
            if len(reports) > 5:
                pytest.fail("asked for ever")
            raise RuntimeError("refused")

    _create()
    finished, _, _ = _process(monkeypatch, decisions, context_length = 65_536, respond = respond)

    assert finished["status"] == "failed"
    assert len(reports) == asked


def test_pages_are_shortened_before_a_file(research_home, monkeypatch):
    file = "Clause. The tenant pays the rent in time. " * 700

    def respond(phase, prompt):
        if phase == "synthesis" and len(_evidence(prompt)) > worker._MAX_SYNTHESIS_EVIDENCE_CHARS:
            raise RuntimeError("context exceeded")

    user = studio_db.get_chat_message("thread-1", "user-1")
    attachment = {"id": "f", "name": "lease.txt", "content": [{"type": "text", "text": file}]}
    studio_db.upsert_chat_message({**user, "attachments": [attachment]})
    _create()
    finished, _, prompts = _process(
        monkeypatch, READ_TO_THE_END, context_length = 65_536, respond = respond
    )

    assert finished["status"] == "completed"
    assert [file.strip() in prompt for _, prompt in prompts["synthesis"]] == [True, True]


@pytest.mark.parametrize(
    "written, total, kept",
    [(1_200, 65_536, False), (1_200, 60_000, False), (16_384, 40_000, True)],
    ids = ["window full", "cut early", "report at its own limit"],
)
def test_a_report_without_room_is_written_again_with_the_old_limit(
    research_home, monkeypatch, written, total, kept
):
    def respond(phase, _prompt):
        if phase == "synthesis":
            usage = {"prompt_tokens": total - written, "completion_tokens": written}
            return "## Findings\n\nThe survey", "", "length", {**usage, "total_tokens": total}
        if phase == "synthesis_recovery":
            return f"## Findings\n\nThe survey is long [survey]({LINKED}).", "", "stop", None

    _create()
    finished, _, prompts = _process(
        monkeypatch, READ_TO_THE_END, context_length = 65_536, respond = respond
    )

    [(_, first)], [(_, second)] = prompts["synthesis"], prompts["synthesis_recovery"]
    assert _paragraphs(_evidence(first)) == _paragraphs(BODY)
    assert (_evidence(second) == _evidence(first)) is kept
    assert kept or len(_evidence(second)) <= worker._MAX_SYNTHESIS_EVIDENCE_CHARS
    assert "The survey is long" in finished["report"]
    assert "Incomplete report" not in finished["report"]
