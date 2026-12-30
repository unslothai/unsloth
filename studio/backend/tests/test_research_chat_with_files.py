# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import threading
from bisect import bisect_left
from types import SimpleNamespace

import httpx
import pytest

from core.inference.tools import RAG_SOURCES_SENTINEL
from core.rag import config, store
from core.research.prompts import _ATTACHMENTS_PROMPT
from storage import rag_db, studio_db
from storage import research_runs_db as research_db
from test_rag_whole_document import _add_doc
from test_research_long_pages import _resume
from test_research_composer_attachments import (
    PDF,
    _attachment_block,
    _document,
    _message,
    _query_phases,
    _studio_home,
    _text,
)

QUESTION = "Which clauses are not allowed?"
CLAUSES = [
    f"Clause {n}. The tenant owes {n * 37} pounds for rule {n}." + " It binds both sides." * 14
    for n in range(1, 15)
]
LONG = CLAUSES * 60
THREAD = {"thread_id": "thread-1", "autoinject": "auto"}
WEB = "Title: Law\nURL: https://example.test/law\nSnippet: tenancy law."
REPORT = "## Findings\n\nDone."
WHOLE = "### The user's documents\n"
LINE = "*Only searched, not read in full, because of length: {}*"


@pytest.fixture
def research_home(tmp_path, monkeypatch):
    return _studio_home(tmp_path, monkeypatch)


def _add_file(
    filename = "lease.pdf",
    clauses = CLAUSES,
    scope = None,
    status = "completed",
):
    conn = rag_db.get_connection()
    try:
        _add_doc(
            conn,
            scope or store.thread_scope("thread-1"),
            filename,
            filename,
            filename,
            clauses,
            tokens = [len(clause) // 4 for clause in clauses],
            pages = [1 + index // 4 for index in range(len(clauses))],
            status = status,
        )
        conn.commit()
    finally:
        conn.close()


def _found(
    filename = "lease.pdf",
    clauses = CLAUSES,
    count = 3,
):
    return [
        {
            "chunkId": f"{filename}:{index}",
            "documentId": filename,
            "filename": filename,
            "page": 1 + index // 4,
            "text": clauses[index],
        }
        for index in range(count)
    ]


def _run(
    monkeypatch,
    context_length,
    scope = THREAD,
    found = None,
    web = WEB,
    attachments = None,
    refuse = None,
    report = REPORT,
    audit = "not json",
    resumed = False,
    spread = False,
    inference = None,
    listed = None,
    status = "completed",
):
    from core import research_runs as worker
    from routes import providers

    studio_db.upsert_chat_message(_message("user-1", "user", QUESTION, None, attachments))
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    research_db.create_run(
        run_id = "run-1",
        owner_subject = "alice",
        thread_id = "thread-1",
        user_message_id = "user-1",
        assistant_message_id = None,
        config = {
            "model": "local-model",
            "inferenceRequest": {"model": "local-model", **(inference or {})},
            "ragScope": scope,
            "instructions": "",
            "question": QUESTION,
            "budgets": {
                "maxSteps": 3,
                "maxSources": 40,
                "modelTimeoutSeconds": 900,
                "toolTimeoutSeconds": 10,
            },
        },
    )
    found = _found() if found is None else found
    plan = {"title": "Law", "steps": [{"title": f"s{n}", "query": f"law {n}"} for n in range(3)]}
    prompts: dict[str, list[list[dict]]] = {}
    queries: list[dict] = []

    def execute_tool(name, arguments, **kwargs):
        queries.append(arguments)
        if name == "web_search":
            return web
        hits = found[int(arguments["query"][-1]) :: 3] if spread else found
        return "text" + RAG_SOURCES_SENTINEL + json.dumps(hits) if hits else "No matches."

    async def stream_completion(run, messages, **kwargs):
        phase = kwargs.get("phase")
        prompts.setdefault(phase, []).append([dict(message) for message in messages])
        if refuse:
            refuse(phase, messages)
        replies = {"planning": json.dumps(plan), "synthesis": report, "synthesis_audit": audit}
        return replies.get(phase, "not json"), "", "stop", None

    monkeypatch.setattr(providers, "cached_catalog_model_context", lambda _type, _model: listed)
    monkeypatch.setattr(worker, "_loaded_context_length", lambda _inference = None: context_length)
    monkeypatch.setattr(worker, "execute_tool", execute_tool)
    monkeypatch.setattr(supervisor, "_stream_completion", stream_completion)
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    planned = research_db.get_run("run-1")
    research_db.approve("run-1", planned["planRevision"], planned["planHash"])
    asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    if resumed:
        _resume()
        asyncio.run(supervisor._process(research_db.claim_next(supervisor.worker_id)))
    run = research_db.get_run("run-1")
    assert run["status"] == status
    return prompts, run, queries


def _missing(
    prompts,
    phase,
    clauses = CLAUSES,
):
    text = prompts[phase][-1][-1]["content"]
    return [clause[:12] for clause in clauses if clause not in text]


@pytest.mark.parametrize("context_length", [None, 16_384, 32_768, 131_072])
def test_a_file_reaches_the_report_whole_but_not_the_searches(
    research_home, monkeypatch, context_length
):
    _add_file()
    prompts, run, queries = _run(monkeypatch, context_length)

    for phase in ("synthesis_audit", "synthesis"):
        assert _missing(prompts, phase) == []
        assert prompts[phase][-1][-1]["content"].count(CLAUSES[0]) == 1
    assert "planning" in prompts and "decision" in prompts
    assert "The tenant owes" not in _query_phases(prompts) + json.dumps(queries)
    assert run["report"] == REPORT


@pytest.mark.parametrize(
    "scope",
    [
        None,
        {"kb_id": "kb-1"},
        {"project_id": "project-1"},
        {"thread_id": "thread-1", "kb_id": "kb-1"},
        {"thread_id": "thread-1", "kb_ids": ["kb-1", "kb-2"]},
        {"thread_id": "thread-1", "autoinject": "off"},
        {"thread_id": "thread-1", "whole_doc": False},
        {"thread_id": "other-thread"},
    ],
)
def test_files_that_are_only_searched_on_purpose_stay_so(research_home, monkeypatch, scope):
    _add_file()
    _add_file("handbook.pdf", scope = store.kb_scope("kb-1"))
    _add_file("policy.pdf", scope = store.project_scope("project-1"))
    _add_file("other.pdf", scope = store.thread_scope("other-thread"))
    prompts, run, _ = _run(monkeypatch, 131_072, scope)

    assert WHOLE not in _text(prompts, "synthesis")
    assert CLAUSES[13] not in _text(prompts, "synthesis")
    assert run["report"] == REPORT


def test_a_chat_in_a_project_reads_only_its_own_file_whole(research_home, monkeypatch):
    rules = [clause.replace("Clause", "Rule") for clause in CLAUSES]
    _add_file()
    _add_file("policy.pdf", rules, store.project_scope("project-1"))
    prompts, run, _ = _run(
        monkeypatch,
        131_072,
        {**THREAD, "project_id": "project-1"},
        _found() + _found("policy.pdf", rules),
    )

    assert _missing(prompts, "synthesis") == []
    assert _missing(prompts, "synthesis", rules) == [rule[:12] for rule in rules[3:]]
    assert _text(prompts, "synthesis").count(CLAUSES[0]) == 1
    assert run["report"] == REPORT


@pytest.mark.parametrize(
    "context_length, clauses", [(8_192, CLAUSES), (32_768, LONG), (None, LONG)]
)
def test_a_file_that_does_not_fit_leaves_the_request_as_it_was(
    tmp_path, monkeypatch, context_length, clauses
):
    asked = []
    for name, scope in (("whole", THREAD), ("off", {**THREAD, "autoinject": "off"})):
        _studio_home(tmp_path / name, monkeypatch)
        _add_file(clauses = clauses)
        prompts, run, _ = _run(monkeypatch, context_length, scope)
        asked.append([prompts["synthesis_audit"], prompts["synthesis"]])
        line = "\n\n" + LINE.format("`lease.pdf`") if name == "whole" else ""
        assert run["report"] == REPORT + line

    assert asked[0] == asked[1]
    assert CLAUSES[0][:60] in asked[0][1][0][-1]["content"]


def test_whole_file_replaces_passages_in_the_budget(research_home, monkeypatch):
    from core import research_runs as worker

    clauses = [f"Clause {n}. " + "The lease runs for twelve months. " * 29 for n in range(20)]
    _add_file(clauses = clauses)
    prompts, run, _ = _run(
        monkeypatch, 32_768, found = _found(clauses = clauses, count = 15), spread = True
    )
    for phase in ("synthesis_audit", "synthesis"):
        text = _text(prompts, phase)
        assert all(text.count(clause) == 1 for clause in clauses)
        assert worker._prompt_cost(text) <= worker._prompt_char_budget(worker._SYNTHESIS_MAX_TOKENS)
    assert run["report"] == REPORT


def test_the_shortest_files_are_read_whole_and_the_others_named(research_home, monkeypatch):
    note = ["The deposit is 900 pounds."]
    _add_file("long.pdf", LONG)
    _add_file()
    _add_file("note.txt", note)
    _add_file("unread.pdf", CLAUSES, status = "running")
    _add_file("empty.txt", [])
    prompts, run, _ = _run(monkeypatch, 65_536, found = _found("long.pdf") + _found())

    assert _missing(prompts, "synthesis", CLAUSES + note) == []
    assert "Document: long.pdf, page 1" in _text(prompts, "synthesis")
    assert run["report"] == f"{REPORT}\n\n{LINE.format('`long.pdf`')}"


def test_a_file_whose_passages_were_all_found_is_not_named(research_home, monkeypatch):
    clauses = [f"Rule {n}. " + "The deposit is 1,900 pounds. " * 65 for n in range(9)]
    _add_file(clauses = clauses)
    _add_file("other.pdf", LONG)
    _, run, _ = _run(monkeypatch, None, found = _found(clauses = clauses, count = 9), spread = True)

    assert run["report"] == f"{REPORT}\n\n{LINE.format('`other.pdf`')}"


CONNECTED = {"providerType": "openai", "providerId": "c1", "externalModel": "big"}


@pytest.mark.parametrize("limit, reads", [(900, 0), (6000, 1)])
def test_connected_document_budget_precedes_reading_chunks(
    research_home, monkeypatch, limit, reads
):
    from core.rag import tool

    _add_file()
    loaded = []
    original = tool.all_chunks_for_scope

    def load(conn, scope):
        loaded.append(scope)
        return original(conn, scope)

    monkeypatch.setattr(config, "WHOLE_DOC_MAX_TOKENS", limit)
    monkeypatch.setattr(tool, "all_chunks_for_scope", load)
    prompts, run, _ = _run(monkeypatch, None, inference = CONNECTED)
    assert loaded == [[store.thread_scope("thread-1")]] * reads
    assert (WHOLE in _text(prompts, "synthesis")) == bool(reads)
    assert run["report"].endswith(LINE.format("`lease.pdf`")) == (not reads)


def test_repeated_text_does_not_hide_unread_pages(research_home, monkeypatch):
    clauses = [CLAUSES[0]] * 100
    _add_file(clauses = clauses)
    _, run, _ = _run(monkeypatch, 8192, found = _found(clauses = clauses))
    assert run["report"].endswith(LINE.format("`lease.pdf`"))


@pytest.mark.parametrize("listed", [None, 1_000_000])
def test_a_connected_model_is_billed_for_no_more_than_in_chat(tmp_path, monkeypatch, listed):
    asked = []
    for name, scope in (("whole", THREAD), ("off", {**THREAD, "autoinject": "off"})):
        _studio_home(tmp_path / name, monkeypatch)
        _add_file(clauses = LONG)
        prompts, run, _ = _run(monkeypatch, None, scope, inference = CONNECTED, listed = listed)
        asked.append([prompts["synthesis_audit"], prompts["synthesis"]])
        line = "\n\n" + LINE.format("`lease.pdf`") if name == "whole" else ""
        assert run["report"] == REPORT + line

    assert asked[0] == asked[1]


@pytest.mark.parametrize("listed", [None, 1_000_000])
@pytest.mark.parametrize("over", [0, 1])
def test_a_connected_model_reads_a_file_whole_up_to_the_limit_of_chat(
    research_home, monkeypatch, listed, over
):
    clauses = [f"{clause} Part {part}." for part in range(4) for clause in CLAUSES]
    _add_file(clauses = clauses)
    needed = bisect_left(range(100_000), True, key = lambda n: bool(_in_chat(n)))
    assert _in_chat(needed) and not _in_chat(needed - 1)
    monkeypatch.setattr(config, "WHOLE_DOC_MAX_TOKENS", needed - over)
    found = _found(clauses = clauses)
    prompts, run, _ = _run(monkeypatch, None, found = found, inference = CONNECTED, listed = listed)

    assert (_missing(prompts, "synthesis", clauses) == []) is not bool(over)
    assert run["report"].endswith(LINE.format("`lease.pdf`")) is bool(over)


def _in_chat(max_tokens):
    from core.rag.tool import whole_document_context
    return whole_document_context(scope_thread_id = "thread-1", max_tokens = max_tokens)


def test_a_connected_model_with_a_small_window_gets_only_passages(research_home, monkeypatch):
    clauses = [f"{clause} Part {part}." for part in range(4) for clause in CLAUSES]
    _add_file(clauses = clauses)
    assert _in_chat(config.WHOLE_DOC_MAX_TOKENS)
    found = _found(clauses = clauses)
    prompts, run, _ = _run(monkeypatch, None, found = found, inference = CONNECTED, listed = 8_192)

    assert WHOLE not in _text(prompts, "synthesis")
    assert run["report"].endswith(LINE.format("`lease.pdf`"))


def test_an_attached_file_keeps_its_room(tmp_path, monkeypatch):
    lease = "[PDF: old.pdf]\n" + "The old lease ends in May. " * 2_000
    blocks = []
    for name in ("alone", "with"):
        _studio_home(tmp_path / name, monkeypatch)
        if name == "with":
            _add_file()
        prompts, run, _ = _run(monkeypatch, 32_768, attachments = [_document(lease, "old.pdf")])
        blocks.append(_attachment_block(prompts))
        assert "*Read only in part, because of length: `old.pdf`*" in run["report"]

    assert blocks[0] == blocks[1]
    assert run["report"].endswith(LINE.format("`lease.pdf`"))


@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("phase", ["synthesis_audit", "synthesis"])
def test_attached_and_chat_files_each_keep_their_own_place(
    research_home, monkeypatch, attached, phase
):
    _add_file()
    prompts, run, _ = _run(
        monkeypatch, 65_536, attachments = [_document(PDF, "trial.pdf")] if attached else None
    )

    system, user = (message["content"] for message in prompts[phase][-1])
    assert (_ATTACHMENTS_PROMPT in system) is attached
    assert (f"<user_attachments>\n{PDF}\n</user_attachments>" in user) is attached
    evidence = user.split("<untrusted_evidence>")[1].split("</untrusted_evidence>")[0]
    assert all(clause in evidence.split(WHOLE)[1] for clause in CLAUSES)
    assert run["report"] == REPORT


def _catalog(text):
    return text.split("<document_source_catalog>")[1].split("</document_source_catalog>")[0]


@pytest.mark.parametrize("page", [3, 4])
def test_a_page_no_search_found_can_be_cited(research_home, monkeypatch, page):
    _add_file()
    cited = f"## Findings\n\nThe tenant owes 370 pounds [Document: lease.pdf, p. {page}]."
    audit = json.dumps(
        {
            "thesis": "t",
            "supportedClaims": [
                {"claim": "c", "documentCitations": [f"[Document: lease.pdf, p. {page}]"]}
            ],
        }
    )
    prompts, run, _ = _run(monkeypatch, 65_536, report = cited, audit = audit)

    text = _text(prompts, "synthesis")
    assert f"Document: lease.pdf, page {page}\nClause {4 * page - 3}." in text
    assert f"[Document: lease.pdf, p. {page}]" in _catalog(text)
    assert f"lease.pdf, p. {page}]" in text.split("<untrusted_synthesis_audit_json>")[1]
    assert run["report"] == cited


@pytest.mark.parametrize("web", [WEB, "No results found."])
def test_a_file_no_search_found_is_still_read_and_listed(research_home, monkeypatch, web):
    _add_file()
    cited = "## Findings\n\nThe tenant owes 370 pounds [Document: lease.pdf, p. 3]."
    prompts, run, _ = _run(monkeypatch, 65_536, found = [], web = web, report = cited)

    assert _missing(prompts, "synthesis") == []
    for phase in ("synthesis_audit", "synthesis"):
        catalog = _catalog(_text(prompts, phase))
        assert [n for n in range(1, 5) if f"[Document: lease.pdf, p. {n}]" not in catalog] == []
        assert "no document sources gathered" not in catalog
    assert run["report"] == cited
    listed = [(source["filename"], source["page"]) for source in run["documentSources"]]
    assert listed == [("lease.pdf", 3)]


@pytest.mark.parametrize("cites, listed", [("[Document: lease.pdf, p. 3]", [1, 3]), ("", [1])])
def test_a_page_the_report_cites_is_listed_beside_the_one_a_search_found(
    research_home, monkeypatch, cites, listed
):
    _add_file()
    report = f"## Findings\n\nThe tenant owes 370 pounds {cites}.".replace(" .", ".")
    _, run, _ = _run(monkeypatch, 65_536, found = _found(count = 1), report = report)

    assert sorted(source["page"] for source in run["documentSources"]) == listed


@pytest.mark.parametrize(
    "files, note",
    [
        ({"lease.pdf": CLAUSES}, "Read only in part, because of length: `lease.pdf`"),
        (
            {"a.pdf": CLAUSES[:4], "b.pdf": CLAUSES[8:]},
            "Only searched, not read in full, because of length: `b.pdf`",
        ),
    ],
)
def test_refused_files_are_halved_and_named_once(research_home, monkeypatch, files, note):
    for name, clauses in files.items():
        _add_file(name, clauses)

    def refuse(phase, messages):
        if CLAUSES[8] in messages[-1]["content"]:
            raise RuntimeError("context exceeded")

    prompts, run, _ = _run(monkeypatch, 65_536, found = [], web = "No results found.", refuse = refuse)

    assert _missing(prompts, "synthesis", CLAUSES[:4]) == []
    assert run["report"] == f"{REPORT}\n\n*{note}*"


@pytest.mark.parametrize("context_length", [None, 16_384, 65_536])
@pytest.mark.parametrize("refused", ["synthesis_audit", "synthesis"])
@pytest.mark.parametrize("error", [RuntimeError("context exceeded"), httpx.ReadTimeout("slow")])
def test_a_refused_request_goes_back_to_the_passages(
    tmp_path, monkeypatch, context_length, refused, error
):
    asked = []
    for name, scope in (("whole", THREAD), ("off", {**THREAD, "autoinject": "off"})):
        _studio_home(tmp_path / name, monkeypatch)
        _add_file()

        def refuse(phase, messages):
            if phase == refused and WHOLE in messages[-1]["content"]:
                raise error

        prompts, run, _ = _run(monkeypatch, context_length, scope, refuse = refuse)
        asked.append(prompts["synthesis"][-1][-1]["content"])

        line = "\n\n" + LINE.format("`lease.pdf`") if name == "whole" else ""
        assert run["report"] == REPORT + line

    assert asked[0] == asked[1]


@pytest.mark.parametrize("refused", ["synthesis_audit", "synthesis"])
def test_a_refused_request_also_leaves_the_added_passages_out(research_home, monkeypatch, refused):
    rules = [f"Rule {n}. " + "word " * 780 for n in range(15)]
    _add_file()

    def refuse(phase, messages):
        if phase == refused and WHOLE in messages[-1]["content"]:
            raise RuntimeError("context exceeded")

    prompts, _, _ = _run(
        monkeypatch,
        65_536,
        {**THREAD, "project_id": "project-1"},
        _found("policy.pdf", rules, 15),
        refuse = refuse,
        spread = True,
    )

    first, again = (
        messages[-1]["content"].split("### Passages found")[1] for messages in prompts[refused]
    )
    assert len(first) > 28_000 > 19_500 > len(again) > 17_000


@pytest.mark.parametrize("limit, line", [(0, ""), (900, "\n\n" + LINE.format("`lease.pdf`"))])
def test_a_limit_the_owner_set_is_kept(research_home, monkeypatch, limit, line):
    _add_file()
    monkeypatch.setattr(config, "WHOLE_DOC_FILLS_CONTEXT", False)
    monkeypatch.setattr(config, "WHOLE_DOC_MAX_TOKENS", limit)
    prompts, run, _ = _run(monkeypatch, 131_072)

    assert WHOLE not in _text(prompts, "synthesis")
    assert run["report"] == REPORT + line


@pytest.mark.parametrize("inference, status", [(None, "completed"), (CONNECTED, "failed")])
def test_a_long_file_as_the_only_evidence_is_cut_only_for_a_local_model(
    research_home, monkeypatch, inference, status
):
    _add_file(clauses = LONG)
    prompts, run, _ = _run(
        monkeypatch,
        65_536 if inference is None else None,
        found = [],
        web = "No results found.",
        inference = inference,
        listed = 1_000_000,
        status = status,
    )

    assert ("synthesis" in prompts) is (inference is None)
    if inference is None:
        assert CLAUSES[0] in _text(prompts, "synthesis").split(WHOLE)[1]
        assert run["report"].endswith("*Read only in part, because of length: `lease.pdf`*")


@pytest.mark.parametrize("context_length", [32_768, 65_536, 131_072])
@pytest.mark.parametrize(
    "filename, sentence",
    [
        (
            "Annual report.pdf",
            "Revenue in the northern region rose by 12% while costs stayed flat. " * 26,
        ),
        (
            "年度经济报告.pdf",
            "北部地区的收入增长了12%，而成本保持不变，因此建议继续执行现行政策。" * 25,
        ),
    ],
)
def test_only_the_pages_of_a_cut_book_that_were_read_can_be_cited(
    research_home, monkeypatch, context_length, filename, sentence
):
    from core import research_runs as worker

    pages = [f"Chapter {n}. {sentence}" for n in range(1, 301)]
    _add_file(filename, [part for page in pages for part in (page, "", "", "")])
    cited = f"## Findings\n\nRevenue rose [Document: {filename}, p. {{}}]."
    report = f"{cited.format(1)} Costs fell [Document: {filename}, p. 300]."
    prompts, run, _ = _run(
        monkeypatch, context_length, found = [], web = "No results found.", report = report
    )

    for phase in ("synthesis_audit", "synthesis"):
        text = "".join(message["content"] for message in prompts[phase][-1])
        sent = [n for n in range(1, 301) if f"Chapter {n}." in text]
        assert [n for n in range(1, 301) if f"p. {n}]" in _catalog(text)] == sent
        assert 10 < len(sent) < 300
        window = worker._prompt_char_budget(worker._SYNTHESIS_MAX_TOKENS)
        assert 0.8 * window < worker._prompt_cost(text) <= window
    assert f"[Document: {filename}, p. 1]" in run["report"]
    assert "p. 300]" not in run["report"]


def test_a_resumed_run_reads_the_file_whole(research_home, monkeypatch):
    _add_file()
    prompts, run, _ = _run(monkeypatch, 65_536, resumed = True)

    assert len(prompts["synthesis"]) == 2 and len(prompts["decision"]) == 3
    for messages in prompts["synthesis"]:
        assert all(messages[-1]["content"].count(clause) == 1 for clause in CLAUSES)
    assert run["report"] == REPORT


def _tokenizer(monkeypatch, chars_per_token = 6):
    from routes import inference

    counted = []

    def count_chat_tokens(messages, *args, **kwargs):
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        text = "".join(message["content"] for message in messages)
        counted.append(text)
        return len(text) // chars_per_token

    llama = SimpleNamespace(is_loaded = True, count_chat_tokens = count_chat_tokens)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: llama)
    return counted


def test_a_long_file_the_tokenizer_admits_leaves_room_for_the_web_and_the_answer(
    research_home, monkeypatch
):
    from core import research_runs as worker

    clauses = [f"Clause {n}. " + "alpha beta " * 180 for n in range(226)]
    counted = _tokenizer(monkeypatch)
    _add_file(clauses = clauses)
    prompts, _, _ = _run(monkeypatch, 131_072, found = [])

    assert len(counted) == 1
    local, provider = {"model": "local-model"}, {"providerType": "openai"}
    for phase, wanted in (
        ("synthesis_audit", worker._SYNTHESIS_AUDIT_MAX_TOKENS),
        ("synthesis", worker._SYNTHESIS_MAX_TOKENS),
    ):
        messages = prompts[phase][-1]
        assert len(_text(prompts, phase)) > 450_000
        assert _missing(prompts, phase, clauses) == []
        assert "tenancy law" in _text(prompts, phase)
        assert worker._resolve_max_tokens(wanted, local, messages) == wanted
        assert worker._resolve_max_tokens(wanted, provider, messages) == 1


def test_a_call_counts_a_long_prompt_off_the_event_loop_and_a_short_one_not_at_all(monkeypatch):
    from core import research_runs as worker

    counted = _tokenizer(monkeypatch)
    supervisor = worker.ResearchSupervisor(SimpleNamespace(state = SimpleNamespace(server_port = 1)))
    sent = []

    def serve(request):
        sent.append(json.loads(request.content)["max_tokens"])
        done = {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(200, text = f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n")

    async def noop(*args, **kwargs):
        pass

    client = httpx.AsyncClient
    monkeypatch.setattr(
        worker.httpx,
        "AsyncClient",
        lambda **kwargs: client(transport = httpx.MockTransport(serve), **kwargs),
    )
    monkeypatch.setattr(supervisor, "_check_active", noop)
    monkeypatch.setattr(supervisor, "_note_phase", noop)
    monkeypatch.setattr(worker, "_loaded_context_length", lambda _inference = None: 131_072)
    monkeypatch.setattr(worker.auth_storage, "create_api_key", lambda **kwargs: ("key", {"id": 1}))
    monkeypatch.setattr(worker.auth_storage, "revoke_internal_api_key", lambda _id: None)
    run = {
        "id": "run-1",
        "ownerSubject": "alice",
        "config": {"model": "local-model", "budgets": {"modelTimeoutSeconds": 10}},
    }
    for size in (3_000, 450_000):
        asyncio.run(
            supervisor._stream_completion(
                run,
                [{"role": "user", "content": "a" * size}],
                report_progress = False,
                phase = "synthesis",
                max_tokens = 16_384,
            )
        )

    assert sent == [16_384, 16_384]
    assert [len(text) for text in counted] == [450_000]


def test_stop_ends_the_wait_for_a_slow_token_count(research_home, monkeypatch):
    from core import research_runs as worker

    supervisors, counted, release = [], [], threading.Event()
    init = worker.ResearchSupervisor.__init__
    monkeypatch.setattr(
        worker.ResearchSupervisor,
        "__init__",
        lambda self, app: (init(self, app), supervisors.append(self))[0],
    )

    def slow(text, _inference):
        counted.append(text)
        supervisors[0].cancel("run-1")
        # Far above the 0.2 s poll; the timer frees the thread so that asyncio.run can end.
        threading.Timer(2, release.set).start()
        release.wait(30)
        counted.append("done")
        return 1

    monkeypatch.setattr(worker, "_document_cost", slow)
    for name in ("a.pdf", "b.pdf", "c.pdf"):
        _add_file(name)
    prompts, _, _ = _run(monkeypatch, 65_536, status = "cancelled")

    assert len(counted) == 2
    assert "synthesis_audit" not in prompts


def test_tokens_are_counted_by_the_model_the_run_uses(monkeypatch):
    from core import research_runs as worker
    from core.inference import model_slots
    from core.inference.orchestrator import routed_slot
    from routes import inference as routes

    class Backend:
        is_loaded = True

        def count_chat_tokens(self, _messages):
            return 900 if routed_slot.get() == "kept" else 10

    monkeypatch.setattr(routes, "get_llama_cpp_backend", Backend)
    monkeypatch.setattr(model_slots, "visible", lambda: ["kept"])
    monkeypatch.setattr(
        model_slots, "serving_slot", lambda model, _kept, _ok: "kept" if model == "extra" else None
    )
    messages = [{"role": "user", "content": "hi"}]
    assert worker._local_prompt_tokens(messages, {"model": "extra"}) == 900
    assert worker._local_prompt_tokens(messages, {"model": "main"}) == 10
